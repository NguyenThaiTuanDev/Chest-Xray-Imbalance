from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path

SEEDS = (7, 42, 132, 2024, 3407)
DATASETS = ("VinDr-CXR", "VinDr-PCXR")
# Resolve relative to this file, not the terminal's current working directory.
SCRIPT_DIR = Path(__file__).resolve().parent
DATASET_PATHS = {
    "VinDr-CXR": (SCRIPT_DIR / "data" / "processed" / "VinDr-CXR").resolve(),
    "VinDr-PCXR": (SCRIPT_DIR / "data" / "processed" / "VinDr-PCXR").resolve(),
}
DEFAULT_OUTPUT_ROOT = (SCRIPT_DIR / "outputs" / "training_std" / "stage2").resolve()


PRESETS = {
    "bce":       dict(loss="bce"),
    "wbce_w0":   dict(loss="wbce", wbce_mode=0),
    "wbce_w1":   dict(loss="wbce", wbce_mode=1),
    "wbce_w2":   dict(loss="wbce", wbce_mode=2),
    "wbce_w3":   dict(loss="wbce", wbce_mode=3),
    "focal_f0":  dict(loss="focal", gamma=0.0, alpha=None),
    "focal_f1":  dict(loss="focal", gamma=2.0, alpha=0.25),
    "focal_f2":  dict(loss="focal", gamma=2.0, alpha=None),
    "focal_f3":  dict(loss="focal", gamma=1.0, alpha=None),
    "focal_f4":  dict(loss="focal", gamma=2.0, alpha=0.75),
    "asl_a0":    dict(loss="asl", gamma_pos=0.0, gamma_neg=0.0, margin=0.0),
    "asl_a1":    dict(loss="asl", gamma_pos=0.0, gamma_neg=4.0, margin=0.05),
    "asl_a2":    dict(loss="asl", gamma_pos=0.0, gamma_neg=2.0, margin=0.05),
    "asl_a3":    dict(loss="asl", gamma_pos=0.0, gamma_neg=4.0, margin=0.0),
}
METRIC_NAMES = ("mAP", "macro_AUC", "macro_F1", "macro_Precision", "macro_Recall")


def log(message):
    print(message, flush=True)


def atomic_torch_save(payload, path):
    import torch
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".writing")
    if tmp.exists():
        tmp.unlink()  # A failed incomplete write, not an existing checkpoint.
    try:
        torch.save(payload, tmp)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def atomic_json_save(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".writing")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=True), encoding="utf-8")
    os.replace(tmp, path)


def append_csv(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if is_new:
            w.writeheader()
        w.writerow(row)
        f.flush()
        os.fsync(f.fileno())


def read_history(path):
    if not Path(path).is_file():
        return []
    with Path(path).open("r", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def get_loss(args, train_labels, device):
    import numpy as np
    import torch
    from src.losses.losses import BCELoss, WBCELoss, FocalLossMultiLabel, AsymmetricLoss
    cfg = PRESETS[args.preset]
    if cfg["loss"] == "bce":
        return BCELoss().to(device)
    if cfg["loss"] == "wbce":
        mode = cfg["wbce_mode"]
        counts = train_labels.sum(axis=0).astype(float)
        n = len(train_labels)
        ratio = (n - counts) / np.maximum(counts, 1.0)
        weights = {0: lambda: np.ones_like(ratio),
                   1: lambda: np.sqrt(ratio),
                   2: lambda: np.clip(ratio, 0, 10),
                   3: lambda: np.clip(ratio, 0, 50)}[mode]()
        log(f"[WBCE] mode={mode}; pos_weight={weights.round(4).tolist()}")
        return WBCELoss(torch.tensor(weights, dtype=torch.float32)).to(device)
    if cfg["loss"] == "focal":
        return FocalLossMultiLabel(gamma=cfg["gamma"], alpha=cfg["alpha"]).to(device)
    return AsymmetricLoss(gamma_pos=cfg["gamma_pos"],
                          gamma_neg=cfg["gamma_neg"], margin=cfg["margin"]).to(device)


def set_seed(seed):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def choose_device(requested):
    import torch
    if requested == "cpu":
        return torch.device("cpu")
    if not torch.cuda.is_available():
        if requested == "cuda":
            raise RuntimeError("--device cuda requested but CUDA is unavailable")
        log("[WARN] CUDA unavailable; falling back to CPU (very slow for DenseNet201)")
        return torch.device("cpu")
    log(f"[GPU] {torch.cuda.get_device_name(0)} | GPUs detected={torch.cuda.device_count()}")
    if torch.cuda.device_count() > 1:
        log("[NOTE] Using GPU 0 only. Multi-GPU DDP requires synchronization of the SupCon queue; no unsafe DataParallel.")
    return torch.device("cuda:0")


def validate_data(dataset_dir):
    paths = [dataset_dir / "labels" / "train_split.csv",
             dataset_dir / "labels" / "val_split.csv", dataset_dir / "train"]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing dataset inputs:\n" + "\n".join(missing))


def config_signature(args):
    return dict(protocol="training_std_v1", dataset=args.dataset, preset=args.preset, seed=args.seed,
                data_dir=str((args.data_dir or DATASET_PATHS[args.dataset]).resolve()),
                val_batch_size=args.val_batch_size, num_workers=args.num_workers, device=args.device,
                loss_parameters=PRESETS[args.preset], epochs=args.epochs,
                batch_size=args.batch_size, accumulation_steps=args.accumulation_steps,
                image_size=args.image_size, queue_size=args.queue_size,
                beta=args.beta, momentum=args.momentum, temperature=args.temperature,
                proj_dim=args.proj_dim, lr=args.lr, weight_decay=args.weight_decay,
                amp=not args.no_amp, pretrained=not args.no_pretrained)


from contextlib import nullcontext
from dataclasses import dataclass
from typing import Optional
import warnings

import numpy as np
import torch
from tqdm.auto import tqdm
from sklearn.metrics import average_precision_score, roc_auc_score, precision_score, recall_score, f1_score

from sklearn.metrics import precision_recall_curve

def find_optimal_thresholds(y,p):
    result=[]
    for a,b in zip(y.T,p.T):
        if np.unique(a).size < 2:
            result.append(0.5); continue
        pr,rc,ts=precision_recall_curve(a,b)
        f=2*pr[:-1]*rc[:-1]/(pr[:-1]+rc[:-1]+1e-12)
        result.append(float(ts[np.argmax(f)]) if len(ts) else 0.5)
    return np.asarray(result)


def _amp(device: torch.device, enabled: bool):
    return torch.autocast(device_type='cuda', dtype=torch.float16) if enabled and device.type == 'cuda' else nullcontext()


def _require_finite(t: torch.Tensor, name: str):
    if not bool(torch.isfinite(t.detach()).all().item()):
        raise FloatingPointError(f'Nonfinite tensor: {name}')


@dataclass
class TrainResult:
    loss: float
    classification_loss: float
    contrastive_loss: float
    optimizer_steps: int
    skipped_steps: int
    valid_queue_at_end: int
    crossimage_disease_anchors: int
    disease_anchors: int
    seen_images: int


def train_supcon_epoch(model, loader, classifier_loss, contrastive_loss, optimizer, scaler,
                       device, beta: float, accumulation_steps: int = 1,
                       max_batches: Optional[int] = None, amp: bool = True,
                       grad_clip: float = 1.0, epoch: int | None = None,
                       total_epochs: int | None = None, progress_every: int = 10) -> TrainResult:
    if accumulation_steps < 1 or beta < 0 or grad_clip <= 0:
        raise ValueError('accumulation_steps >= 1, beta >= 0 and grad_clip > 0 required')
    if max_batches is not None and max_batches < 1:
        raise ValueError('max_batches must be >= 1')
    model.train()
    optimizer.zero_grad(set_to_none=True)
    count_batches = len(loader)
    if count_batches == 0:
        raise ValueError('Empty train loader')
    if max_batches is not None:
        count_batches = min(count_batches, max_batches)
    sums = {'loss': 0.0, 'cls': 0.0, 'con': 0.0, 'images': 0,
            'disease': 0, 'cross': 0, 'steps': 0, 'skipped': 0}
    consecutive_skips = 0
    max_consecutive_skips = 5
    desc = f'TRAIN {epoch}/{total_epochs}' if epoch is not None and total_epochs is not None else 'TRAIN'
    pbar = tqdm(loader, total=count_batches, desc=desc, unit='batch', dynamic_ncols=True,
                mininterval=1.0, leave=True, disable=True)
    try:
        for i, (view_q, view_k, labels) in enumerate(pbar):
            if i >= count_batches:
                break
            view_q = view_q.to(device, non_blocking=True)
            view_k = view_k.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True).float()
            group_start = (i // accumulation_steps) * accumulation_steps
            group_len = min(accumulation_steps, count_batches - group_start)
            with _amp(device, amp):
                logits, q, k = model(view_q, view_k)
                cls = classifier_loss(logits, labels)
                if beta != 0:
                    queue_f, queue_l = model.get_valid_queue()
                    con, stats = contrastive_loss(q, k, labels, queue_f, queue_l, return_stats=True)
                else:
                    con = q.float().sum() * 0.0
                    stats = {'n_disease_anchors': int((labels.sum(1) > 0).sum().item()),
                             'n_disease_with_crossimage_positive': 0}
                total = cls.float() + beta * con.float()
            _require_finite(total, 'total train loss')
            scaler.scale(total / group_len).backward()
            # Preserve original queue semantics: the current keys become available to later batches.
            # The current batch itself was not in the queue when contrastive loss was computed.
            with torch.no_grad():
                model.dequeue_and_enqueue(k, labels)
            current_batch = labels.shape[0]
            sums['images'] += current_batch
            sums['loss'] += float(total.detach()) * current_batch
            sums['cls'] += float(cls.detach()) * current_batch
            sums['con'] += float(con.detach()) * current_batch
            sums['disease'] += stats['n_disease_anchors']
            sums['cross'] += stats['n_disease_with_crossimage_positive']

            if (i + 1) % accumulation_steps == 0 or i + 1 == count_batches:
                # GradScaler expects unscale_, then optional gradient clipping, then step/update.
                # Nonfinite gradients can appear in fp16 even with finite forward loss.
                scaler.unscale_(optimizer)
                norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), grad_clip, error_if_nonfinite=False
                )
                finite_norm = bool(torch.isfinite(norm).item())
                if not finite_norm and not scaler.is_enabled():
                    optimizer.zero_grad(set_to_none=True)
                    raise FloatingPointError(
                        f'Nonfinite gradient norm without AMP at epoch={epoch}, batch={i + 1}'
                    )

                old_scale = float(scaler.get_scale()) if scaler.is_enabled() else None
                # With AMP, GradScaler.step() automatically SKIPS optimizer.step when inf/nan
                # was found during unscale_(). Its update() decreases the scale.
                scaler.step(optimizer)
                scaler.update()
                new_scale = float(scaler.get_scale()) if scaler.is_enabled() else None
                did_step = finite_norm and (
                    not scaler.is_enabled() or new_scale >= old_scale
                )
                if did_step:
                    model.update_momentum_encoder()
                    sums['steps'] += 1
                    consecutive_skips = 0
                else:
                    sums['skipped'] += 1
                    consecutive_skips += 1
                    warnings.warn(
                        f'AMP skipped optimizer step at epoch={epoch}, batch={i + 1}; '
                        f'grad_norm={float(norm):.5g}, loss_scale={old_scale}->{new_scale}; '
                        f'consecutive_skips={consecutive_skips}',
                        RuntimeWarning,
                    )
                    if consecutive_skips >= max_consecutive_skips:
                        optimizer.zero_grad(set_to_none=True)
                        raise FloatingPointError(
                            f'{consecutive_skips} consecutive skipped optimizer steps. '
                            'Investigate gradients, loss scale and data.'
                        )
                optimizer.zero_grad(set_to_none=True)

            if (i + 1) % max(1, progress_every) == 0 or i + 1 == count_batches:
                mem = f'{torch.cuda.memory_allocated(device) / (1024**3):.2f}G' if device.type == 'cuda' else 'CPU'
                pbar.set_postfix({
                    'loss': f"{sums['loss']/sums['images']:.4f}",
                    'bce': f"{sums['cls']/sums['images']:.4f}",
                    'supcon': f"{sums['con']/sums['images']:.4f}",
                    'queue': int(model.queue_count.item()),
                    'skipped': sums['skipped'],
                    'vram': mem,
                }, refresh=False)
    finally:
        pbar.close()
    if sums['images'] == 0:
        raise RuntimeError('No images trained')
    return TrainResult(
        loss=sums['loss']/sums['images'],
        classification_loss=sums['cls']/sums['images'],
        contrastive_loss=sums['con']/sums['images'],
        optimizer_steps=sums['steps'], skipped_steps=sums['skipped'],
        valid_queue_at_end=int(model.queue_count.item()),
        crossimage_disease_anchors=sums['cross'], disease_anchors=sums['disease'],
        seen_images=sums['images'],
    )


@torch.no_grad()
def validate_supcon(model, loader, classifier_loss, device, amp=True, max_batches=None,
                    epoch: int | None = None, total_epochs: int | None = None,
                    progress_every: int = 10):
    """Val only: AP and AUC omit single-class labels; thresholds fitted to val only.

    Macro F1, precision, recall computed on same valid-class mask for stable
    comparability. Invalid labels return NaN per label, not artificially zero AP.
    """
    model.eval()
    all_targets, all_scores = [], []
    loss_sum, n = 0.0, 0
    val_batches = min(len(loader), max_batches) if max_batches is not None else len(loader)
    desc = f'VAL {epoch}/{total_epochs}' if epoch is not None and total_epochs is not None else 'VAL'
    pbar = tqdm(loader, total=val_batches, desc=desc, unit='batch', dynamic_ncols=True,
                mininterval=1.0, leave=True, disable=True)
    try:
        for i, (images, labels) in enumerate(pbar):
            if max_batches is not None and i >= max_batches:
                break
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True).float()
            logits = model(images).float()
            _require_finite(logits, "validation logits")
            loss = classifier_loss(logits, labels)
            _require_finite(loss, "validation loss")
            probs = torch.sigmoid(logits)
            _require_finite(probs, 'validation probabilities')
            bs = labels.shape[0]
            loss_sum += float(loss.detach())*bs
            n += bs
            all_targets.append(labels.cpu().numpy())
            all_scores.append(probs.cpu().numpy())
            if (i + 1) % max(1, progress_every) == 0 or i + 1 == val_batches:
                pbar.set_postfix({'val_loss': f'{loss_sum/n:.4f}', 'images': n}, refresh=False)
    finally:
        pbar.close()
    if not n:
        raise ValueError('Validation loader yielded no samples')
    y_true = np.concatenate(all_targets, axis=0).astype(np.int64)
    y_prob = np.concatenate(all_scores, axis=0).astype(np.float64)
    valid = np.array([len(np.unique(y_true[:, j])) == 2 for j in range(y_true.shape[1])])
    thresholds = find_optimal_thresholds(y_true, y_prob).astype(float)
    if valid.any():
        aps = np.array([average_precision_score(y_true[:, j],y_prob[:, j]) if valid[j] else np.nan
                        for j in range(y_true.shape[1])], dtype=float)
        aucs = np.array([roc_auc_score(y_true[:, j],y_prob[:, j]) if valid[j] else np.nan
                         for j in range(y_true.shape[1])], dtype=float)
        yt, yp = y_true[:,valid], (y_prob[:,valid]>=thresholds[valid]).astype(np.int64)
        metrics = dict(mAP=float(np.nanmean(aps)), macro_AUC=float(np.nanmean(aucs)),
                       macro_F1=float(np.mean([f1_score(yt[:,j],yp[:,j],zero_division=0) for j in range(yt.shape[1])])),
                       macro_Precision=float(np.mean([precision_score(yt[:,j],yp[:,j],zero_division=0) for j in range(yt.shape[1])])),
                       macro_Recall=float(np.mean([recall_score(yt[:,j],yp[:,j],zero_division=0) for j in range(yt.shape[1])])))
    else:
        aps = np.full(y_true.shape[1], np.nan)
        metrics = dict(mAP=float('nan'), macro_AUC=float('nan'), macro_F1=float('nan'),
                       macro_Precision=float('nan'), macro_Recall=float('nan'))
    return dict(val_loss=loss_sum/n, n_images=n, n_valid_classes=int(valid.sum()),
                thresholds=thresholds.tolist(), per_class_AP=aps.tolist(), **metrics)


def run_single(args):
    import numpy as np
    import pandas as pd
    import torch
    from torch.utils.data import DataLoader
    from src.data.dataset import VinDrDataset
    from src.data.transforms import get_transforms
    from src.data.contrastive_dataset import ContrastiveVinDrDataset
    from src.models.builder import build_model
    from src.losses.contrastive_loss import MultiLabelQueueContrastiveLoss

    set_seed(args.seed)
    device = choose_device(args.device)
    root = args.output_root.resolve()
    data_dir = Path(args.data_dir).resolve() if args.data_dir else DATASET_PATHS[args.dataset]
    validate_data(data_dir)
    final = root / "checkpoints" / args.dataset / f"seed{args.seed}" / f"best_{args.preset}_supcon_seed{args.seed}.pth"
    work = root / "_work" / args.dataset / args.preset / f"seed{args.seed}"
    latest = work / "latest.pth"
    history = work / "history.csv"
    config_path = work / "config.json"
    report_path = root / "csv" / "training" / args.dataset / f"seed{args.seed}" / f"{args.preset}.csv"
    summary_path = root / "csv" / f"{args.dataset}_{args.preset}_seed{args.seed}_summary.json"
    signature = config_signature(args)
    # BEST is considered complete only when its summary confirms the same config.
    # No automatic deletion or silent overwrite of existing checkpoints.
    if summary_path.is_file():
        summ = json.loads(summary_path.read_text(encoding="utf-8"))
        if not final.is_file() or not summ.get("complete") or summ.get("signature") != signature:
            raise RuntimeError("Existing completion summary/BEST mismatch; inspect manually.")
        log(f"[SKIP] Verified completed run: {args.dataset} {args.preset} seed{args.seed}")
        return "skipped"
    if final.is_file() and not args.resume:
        raise RuntimeError(f"Unfinished run already has a BEST checkpoint: {final}. Use --resume.")
    if final.is_file() and not (work / "latest.pth").is_file():
        raise RuntimeError("BEST without completion summary or latest resume checkpoint. Inspect manually.")
    if args.discard_partial:
        raise ValueError("Automatic discard is disabled. Archive/remove the specific _work folder manually after checking its contents.")
    work.mkdir(parents=True, exist_ok=True)
    if config_path.is_file():
        old = json.loads(config_path.read_text(encoding="utf-8"))
        if old != signature:
            raise ValueError(f"Saved config differs; cannot resume: {config_path}")
    else:
        other = [p.name for p in work.iterdir() if p.name != "config.json"]
        if other:
            raise RuntimeError(f"Unexpected work files without config: {other}")
        atomic_json_save(signature, config_path)
    if latest.is_file() and not args.resume:
        raise RuntimeError(f"A partial run exists at {latest}. Add --resume to continue.")
    if args.resume and not latest.is_file():
        log("[RESUME] No latest.pth yet: starting cleanly from epoch 1 (validated config-only state).")
        extras = [p.name for p in work.iterdir() if p.name not in ("config.json",)]
        if extras:
            raise RuntimeError(f"Unexpected partial state without latest.pth: {extras}; inspect manually.")

    log(f"[DATA] Loading {data_dir}")
    train_ds = ContrastiveVinDrDataset(data_dir, args.dataset, args.image_size, strict_images=True)
    val_ds = VinDrDataset(csv_file=data_dir / "labels" / "val_split.csv",
                          img_dir=data_dir / "train", dataset_name=args.dataset,
                          transform=get_transforms("val", args.image_size), strict_images=True)
    if set(train_ds.df["image_id"].astype(str)) & set(val_ds.df["image_id"].astype(str)):
        raise ValueError("Train/validation image_id overlap")
    if train_ds.classes != val_ds.classes:
        raise ValueError("Train/validation class order mismatch")
    generator = torch.Generator()
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=device.type == "cuda",
                              generator=generator, persistent_workers=False)
    val_loader = DataLoader(val_ds, batch_size=args.val_batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=device.type == "cuda",
                            persistent_workers=False)
    log(f"[DATA READY] train={len(train_ds)} | val={len(val_ds)} | steps/epoch={len(train_loader)}")
    log("[MODEL] Loading ImageNet DenseNet201 + momentum encoder ...")
    model = build_model("lcl_densenet201", num_classes=14,
                        pretrained=not args.no_pretrained,
                        proj_dim=args.proj_dim, queue_size=args.queue_size,
                        momentum=args.momentum).to(device)
    loss_cls = get_loss(args, train_ds.labels.numpy(), device)
    loss_con = MultiLabelQueueContrastiveLoss(temperature=args.temperature).to(device)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                   lr=args.lr, weight_decay=args.weight_decay)
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not args.no_amp))
    except (TypeError, AttributeError):
        scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda" and not args.no_amp))

    start_epoch, best_map, best_epoch = 1, float("-inf"), 0
    if args.resume and latest.is_file():
        log(f"[RESUME] Loading {latest}")
        ck = torch.load(latest, map_location="cpu", weights_only=False)
        if ck["signature"] != signature:
            raise ValueError("Latest checkpoint is incompatible with this run")
        model.load_state_dict(ck["model_state"], strict=True)
        optimizer.load_state_dict(ck["optimizer_state"])
        for state in optimizer.state.values():
            for key, value in state.items():
                if torch.is_tensor(value):
                    state[key] = value.to(device)
        scaler.load_state_dict(ck["scaler_state"])
        torch.set_rng_state(ck["rng_torch"].cpu())
        np.random.set_state(ck["rng_numpy"])
        random.setstate(ck["rng_python"])
        if device.type == "cuda" and ck.get("rng_cuda") is not None:
            torch.cuda.set_rng_state_all(ck["rng_cuda"])
        start_epoch = int(ck["epoch"]) + 1
        best_map, best_epoch = float(ck["best_val_map"]), int(ck["best_epoch"])
        stored = read_history(history)
        if len(stored) == start_epoch - 2 and ck.get("epoch_row"):
            append_csv(history, ck["epoch_row"])
        elif len(stored) != start_epoch - 1:
            raise RuntimeError("History and latest checkpoint disagree: manual recovery required")
        if best_epoch:
            # On an interruption after saving latest but before publishing BEST,
            # latest contains the winning weights only when it was itself the best epoch.
            if not final.is_file():
                if best_epoch != ck["epoch"]:
                    raise RuntimeError("BEST missing and latest is not the best epoch; refusing reconstruction")
                atomic_torch_save(dict(model_state=ck["model_state"], epoch=ck["epoch"],
                                       best_val_map=best_map, validation=ck["validation"],
                                       config=signature, dataset=args.dataset, seed=args.seed,
                                       loss_tag=args.preset), final)
                log(f"[RECOVERY] Published BEST at epoch {best_epoch} from latest")
            else:
                best_meta = torch.load(final, map_location="cpu", weights_only=False)
                saved_epoch = int(best_meta.get("epoch", -1))
                if best_meta.get("config") != signature or saved_epoch > best_epoch:
                    raise RuntimeError("Published BEST metadata is inconsistent; inspect manually")
                if saved_epoch < best_epoch:
                    if best_epoch != ck["epoch"]:
                        raise RuntimeError("Published BEST is stale and cannot be recovered from latest")
                    atomic_torch_save(dict(model_state=ck["model_state"], epoch=ck["epoch"],
                                           best_val_map=best_map, validation=ck["validation"],
                                           config=signature, dataset=args.dataset, seed=args.seed,
                                           loss_tag=args.preset), final)
                    log(f"[RECOVERY] Updated BEST at epoch {best_epoch} from latest")
                del best_meta
        log(f"[RESUMED] starting epoch {start_epoch}; best_val_mAP={best_map:.5f}")
        del ck

    for epoch in range(start_epoch, args.epochs + 1):
        set_seed(args.seed + epoch)
        if hasattr(train_ds.transform, "set_random_seed"):
            train_ds.transform.set_random_seed(args.seed + epoch)
        t0 = time.monotonic()
        generator.manual_seed(args.seed + epoch)
        log(f"\n{'='*70}\n[TRAIN] {args.dataset} {args.preset} seed{args.seed} | epoch {epoch}/{args.epochs}")
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        result = train_supcon_epoch(model, train_loader, loss_cls, loss_con, optimizer, scaler,
                                   device, beta=args.beta,
                                   accumulation_steps=args.accumulation_steps,
                                   amp=(device.type == "cuda" and not args.no_amp),
                                   progress_every=args.progress_every,
                                   epoch=epoch, total_epochs=args.epochs)
        log(f"[VAL] {args.dataset} {args.preset} seed{args.seed} | epoch {epoch}/{args.epochs}")
        val = validate_supcon(model, val_loader, loss_cls, device,
                              amp=(device.type == "cuda" and not args.no_amp),
                              epoch=epoch, total_epochs=args.epochs,
                              progress_every=args.progress_every)
        val_map = float(val["mAP"])
        improved = bool(np.isfinite(val_map) and val_map > best_map)
        if improved:
            best_map, best_epoch = val_map, epoch
        vram = round(torch.cuda.max_memory_allocated(device) / 1024**3, 3) if device.type == "cuda" else 0.
        row = dict(dataset=args.dataset, loss_tag=args.preset, seed=args.seed,
                   epoch=epoch, train_loss=result.loss,
                   cls_loss=result.classification_loss, supcon_loss=result.contrastive_loss,
                   val_loss=val["val_loss"],
                   **{k:val[k] for k in METRIC_NAMES},
                   best_val_mAP=best_map, best_epoch=best_epoch,
                   queue_count=result.valid_queue_at_end, optimizer_steps=result.optimizer_steps,
                   skipped_steps=result.skipped_steps, train_images_seen=result.seen_images,
                   vram_peak_gib=vram, epoch_seconds=round(time.monotonic()-t0, 1))
        payload = dict(epoch=epoch, model_state=model.state_dict(),
                       optimizer_state=optimizer.state_dict(), scaler_state=scaler.state_dict(),
                       signature=signature, best_val_map=best_map, best_epoch=best_epoch,
                       validation=val,
                       rng_torch=torch.get_rng_state(), rng_numpy=np.random.get_state(),
                       rng_python=random.getstate(),
                       rng_cuda=torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
                       epoch_row=row)
        # Temporary latest for resume; BEST is the only published checkpoint.
        atomic_torch_save(payload, latest)
        if improved:
            # Only ONE published model checkpoint per loss. Atomic replacement means
            # earlier best weights remain intact if interrupted during writing.
            atomic_torch_save(dict(model_state=payload["model_state"],
                                   epoch=epoch, best_val_map=best_map,
                                   validation=val, config=signature,
                                   dataset=args.dataset, seed=args.seed,
                                   loss_tag=args.preset), final)
            log(f"[BEST UPDATED] epoch={epoch}, Val mAP={best_map:.5f}: {final}")
        append_csv(history, row)
        log(f"[EPOCH DONE] {epoch}/{args.epochs} | Val mAP={val_map:.5f} | "
            f"best={best_map:.5f} (epoch {best_epoch}) | VRAM_peak={vram:.2f} GiB | "
            f"{row['epoch_seconds']}s")

    if not final.is_file():
        raise RuntimeError("No finite Validation mAP; refusing to finalize without a BEST checkpoint")
    ck = torch.load(final, map_location="cpu", weights_only=False)
    if ck.get("config") != signature or ck.get("epoch") != best_epoch:
        raise RuntimeError("Final BEST checkpoint metadata mismatch")
    del ck
    log(f"[BEST] {final} | best epoch {best_epoch}/{args.epochs}, Val mAP={best_map:.5f}")
    # Commit one run CSV atomically (not duplicated on interrupted export).
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_tmp = report_path.with_suffix(".csv.writing")
    shutil.copyfile(history, report_tmp)
    os.replace(report_tmp, report_path)
    atomic_json_save(dict(dataset=args.dataset, seed=args.seed, loss_tag=args.preset,
                          best_epoch=best_epoch, best_val_mAP=best_map,
                          checkpoint=str(final), complete=True, signature=signature), summary_path)
    shutil.rmtree(work)
    log(f"[DONE] {args.dataset} {args.preset} seed{args.seed}: ONE BEST .pth published; temporary resume checkpoint removed")
    return "completed"


def build_parser():
    p = argparse.ArgumentParser(
        description="Stage 2: one VinDr dataset + one seed, 14 original Loss presets + Momentum SupCon"
    )
    p.add_argument("--dataset", choices=DATASETS, default="VinDr-PCXR")
    p.add_argument("--seed", type=int, choices=SEEDS, default=7)
    p.add_argument("--preset", choices=("all", *PRESETS), default="all")
    p.add_argument("--data-dir", type=Path, default=None,
                   help="Override the selected local dataset path (default: ../data/processed/<dataset>).")
    p.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--val-batch-size", type=int, default=8)
    p.add_argument("--accumulation-steps", type=int, default=2)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--image-size", type=int, default=512)
    p.add_argument("--queue-size", type=int, default=1024)
    p.add_argument("--proj-dim", type=int, default=128)
    p.add_argument("--momentum", type=float, default=0.999)
    p.add_argument("--temperature", type=float, default=0.07)
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--progress-every", type=int, default=10)
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--resume", action="store_true",
                   help="Continue each loss from last complete epoch; start new losses from epoch 1")
    p.add_argument("--discard-partial", action="store_true", help="Disabled for safety")
    p.add_argument("--overwrite", action="store_true", help="Disabled for safety")
    p.add_argument("--confirm-overwrite", action="store_true", help="Disabled for safety")
    p.add_argument("--list", action="store_true", help="Show 14 original presets and exit")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    if any(v <= 0 for v in (args.epochs, args.batch_size, args.val_batch_size,
                             args.accumulation_steps, args.image_size, args.queue_size,
                             args.progress_every)):
        raise ValueError("Epochs/batches/queue/image_size/progress_every must be positive")
    if args.lr <= 0 or args.weight_decay < 0 or args.proj_dim <= 0:
        raise ValueError("Invalid optimizer/projection settings")
    if args.num_workers < 0 or not 0 < args.temperature <= 1 or args.beta < 0 or not 0 <= args.momentum < 1:
        raise ValueError("Invalid num_workers, temperature, beta, or momentum")
    if args.discard_partial or args.overwrite or args.confirm_overwrite:
        raise ValueError("Destructive options disabled; archive old results manually before rerunning")
    names = list(PRESETS) if args.preset == "all" else [args.preset]
    log(f"[PLAN] dataset={args.dataset} | seed={args.seed} | {len(names)} Loss | "
        f"batch={args.batch_size} accum={args.accumulation_steps} | SupCon batch={args.batch_size}")
    log(f"[PATH] data={(args.data_dir or DATASET_PATHS[args.dataset]).resolve()}")
    log(f"[PATH] output={args.output_root.resolve()}")
    if args.list:
        for index, key in enumerate(names, 1):
            log(f"[PRESET] {index:02}/{len(names):02} {key}: {PRESETS[key]}")
        return 0
    for i, preset in enumerate(names, 1):
        args.preset = preset
        log(f"\n[LOSS {i:02}/{len(names):02}] {args.dataset} seed{args.seed} {preset}")
        run_single(args)
    log(f"[ALL DONE] Completed or skipped {len(names)} presets for {args.dataset} seed{args.seed}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        log(f"[FAILED] {type(exc).__name__}: {exc}")
        raise
