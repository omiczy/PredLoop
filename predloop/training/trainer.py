"""Neural optimization, inference and fixed-parameter learning curves."""

from __future__ import annotations

import time
from typing import List

import numpy as np

from predloop.features.sequence import codes_to_onehot
from predloop.models.registry import (
    ARCH_KEYS,
    SEQUENCE_MODELS,
    TREE_MODELS,
    build_torch_classes,
)
from predloop.models.tree_models import tree_spec
from predloop.training.cross_validation import (
    shuffled_group_splits,
    stratified_subsample,
)
from predloop.training.evaluation import safe_auc
from predloop.training.weighting import equal_species_weights, fit_tree
from predloop.utils.common import seed_everything
from predloop.utils.context import settings
from predloop.utils.logger import format_params, log, progress_bar


def predict_torch(model, name, X, seq_codes, idx, device, batch=512):
    """Batched inference so a whole split never has to sit on the GPU at once."""
    import torch

    model.eval()
    idx = np.asarray(idx)
    outputs = []
    with torch.no_grad():
        for start in range(0, len(idx), max(1, batch)):
            chunk = idx[start : start + max(1, batch)]
            features = torch.tensor(X[chunk], dtype=torch.float32).to(device)
            if name in SEQUENCE_MODELS:
                first = codes_to_onehot(torch.from_numpy(seq_codes[0][chunk]), device)
                second = codes_to_onehot(torch.from_numpy(seq_codes[1][chunk]), device)
                logits = model(features, first, second)
            else:
                logits = model(features)
            outputs.append(torch.sigmoid(logits).detach().cpu().numpy())
    return np.concatenate(outputs) if outputs else np.zeros(0, dtype=float)


def fit_torch(
    name,
    X,
    y,
    seq_codes,
    train_idx,
    val_idx,
    params,
    feature_groups,
    seed,
    patience,
    batch,
    log_every=0,
    prefix="",
    *,
    species=None,
):
    """Train one torch model; ``val_idx`` is used only for early stopping."""
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Transformer, MLP, Hybrid = build_torch_classes(feature_groups, X.shape[1])
    cls = Transformer if name == "transformer" else MLP if name == "mlp" else Hybrid
    arch = {k: v for k, v in params.items() if k in ARCH_KEYS}
    model = cls(**arch).to(device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=params["learning_rate"], weight_decay=params["weight_decay"]
    )
    epochs = max(1, int(params["epochs"]))
    warm = min(int(params.get("warmup", 0)), max(0, epochs - 1))
    cosine = max(1, epochs - warm)
    if warm:
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            opt,
            [
                torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.1, total_iters=warm),
                torch.optim.lr_scheduler.CosineAnnealingLR(
                    opt, T_max=cosine, eta_min=params["learning_rate"] * 0.01
                ),
            ],
            milestones=[warm],
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=cosine, eta_min=params["learning_rate"] * 0.01
        )
    if settings.multi:
        loss_fn = torch.nn.BCEWithLogitsLoss(reduction="none")
        weights = np.ones(len(train_idx)) if species is None else equal_species_weights(species[train_idx])
    else:
        loss_fn = torch.nn.BCEWithLogitsLoss()
    batch_size = int(params["batch_size"])
    tensors = [torch.tensor(X[train_idx], dtype=torch.float32)]
    if name in SEQUENCE_MODELS:
        tensors += [torch.from_numpy(seq_codes[0][train_idx]), torch.from_numpy(seq_codes[1][train_idx])]
    tensors.append(torch.tensor(y[train_idx], dtype=torch.float32))
    if settings.multi:
        tensors.append(torch.tensor(weights, dtype=torch.float32))
    loader = DataLoader(TensorDataset(*tensors), batch_size, shuffle=True)
    best_auc, best_state, best_epoch, waited = -np.inf, None, epochs, 0
    history: List[dict] = []
    for epoch in range(epochs):
        model.train()
        if settings.multi:
            running = 0.0
        else:
            running, batches = 0.0, 0
        for chunk in loader:
            opt.zero_grad()
            if name in SEQUENCE_MODELS:
                if settings.multi:
                    features, first, second, targets, batch_weights = chunk
                else:
                    features, first, second, targets = chunk
                logits = model(
                    features.to(device), codes_to_onehot(first, device), codes_to_onehot(second, device)
                )
            else:
                if settings.multi:
                    features, targets, batch_weights = chunk
                else:
                    features, targets = chunk
                logits = model(features.to(device))
            if settings.multi:
                loss = (loss_fn(logits, targets.to(device)) * batch_weights.to(device)).mean()
            else:
                loss = loss_fn(logits, targets.to(device))
            loss.backward()
            opt.step()
            if settings.multi:
                running += float(loss.item()) * len(targets)
            else:
                running += float(loss.item())
                batches += 1
        scheduler.step()
        if settings.multi:
            train_loss = running / len(train_idx)
        else:
            train_loss = running / max(1, batches)
        if val_idx is None:
            history.append({"epoch": epoch + 1, "train_loss": train_loss})
            if log_every and (epoch + 1) % log_every == 0:
                log(
                    "%sepoch %3d/%-3d | lr %.3g | train loss %.4f"
                    % (prefix, epoch + 1, epochs, opt.param_groups[0]["lr"], train_loss)
                )
            continue
        auc = safe_auc(y[val_idx], predict_torch(model, name, X, seq_codes, val_idx, device, batch))
        history.append({"epoch": epoch + 1, "train_loss": train_loss, "inner_val_auc": auc})
        if np.isfinite(auc) and auc > best_auc:
            best_auc, best_epoch, waited = auc, epoch + 1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            waited += 1
        if log_every and (epoch + 1) % log_every == 0:
            log(
                "%sepoch %3d/%-3d | lr %.3g | train loss %.4f | inner validation AUC %.4f | best %.4f@%d | patience %d/%d"
                % (
                    prefix,
                    epoch + 1,
                    epochs,
                    opt.param_groups[0]["lr"],
                    train_loss,
                    auc,
                    best_auc,
                    best_epoch,
                    waited,
                    patience,
                )
            )
        if waited >= patience:
            if log_every:
                log(
                    "%sEarly stopping at epoch %d after %d epochs without improvement"
                    % (prefix, epoch + 1, waited)
                )
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_epoch, (best_auc if np.isfinite(best_auc) else np.nan), history, device


def learning_curve(
    name, X, y, groups, seq_train, params, fractions, cv, args, cfg, feature_groups, *, species=None
):
    rows = []
    rng = np.random.RandomState(42)
    splits = shuffled_group_splits(X, y, groups, cv, 42)
    total_points = len(fractions) * len(splits)
    log(
        "   [Learning curve] %s | training fractions=%d | folds=%d | points=%d | fixed hyperparameters %s"
        % (name, len(fractions), len(splits), total_points, format_params(params))
    )
    done_points = 0
    for fraction in fractions:
        for fold, (train_idx, val_idx) in enumerate(splits):
            record = {
                "model": name,
                "fraction": fraction,
                "fold": fold,
                "n_train": np.nan,
                "train_auc": np.nan,
                "validation_auc": np.nan,
                "error": "",
            }
            point_started = time.perf_counter()
            try:
                subset = stratified_subsample(train_idx, y, fraction, rng)
                record["n_train"] = int(len(subset))
                if name in TREE_MODELS:
                    estimator, _ = tree_spec(name, args.num_cpus, 42, cfg)
                    estimator.set_params(**params)
                    fit_tree(estimator, X[subset], y[subset], None if species is None else species[subset])
                    train_pred = estimator.predict_proba(X[subset])[:, 1]
                    val_pred = estimator.predict_proba(X[val_idx])[:, 1]
                else:
                    model, _, _, _, device = fit_torch(
                        name,
                        X,
                        y,
                        seq_train,
                        subset,
                        None,
                        params,
                        feature_groups,
                        42,
                        args.patience,
                        args.predict_batch,
                        species=species,
                    )
                    train_pred = predict_torch(
                        model, name, X, seq_train, subset, device, args.predict_batch
                    )
                    val_pred = predict_torch(model, name, X, seq_train, val_idx, device, args.predict_batch)
                record["train_auc"] = safe_auc(y[subset], train_pred)
                record["validation_auc"] = safe_auc(y[val_idx], val_pred)
            except Exception as exc:
                record["error"] = repr(exc)
                print(
                    "Learning curve point failed (%s, fraction=%s, fold=%d): %r"
                    % (name, fraction, fold, exc)
                )
            done_points += 1
            log(
                "      fraction %.2f | fold %d/%d | n_train %s | train AUC %.4f | validation AUC %.4f | %.1fs | %s"
                % (
                    fraction,
                    fold + 1,
                    len(splits),
                    record["n_train"],
                    record["train_auc"],
                    record["validation_auc"],
                    time.perf_counter() - point_started,
                    progress_bar(done_points, total_points),
                )
            )
            rows.append(record)
    return rows
