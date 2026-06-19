"""
╔══════════════════════════════════════════════════════════════════════════════╗
║          DRISHTI — ST-GCN Trainer                                           ║
║          X_train.npy + y_train.npy  →  drishti_stgcn_best.pth              ║
╚══════════════════════════════════════════════════════════════════════════════╝

Input tensors
    X_train : (N, 3, 30, 17, 2)   — (samples, C, T, V, M)
    y_train : (N,)                 — 0 = normal, 1 = violence

Architecture
    4 × ST-GCN blocks (64 → 64 → 128 → 256 channels)
    Each block = Spatial GCN  +  Temporal Conv  +  BN  +  ReLU  +  Dropout
    Global Average Pooling  →  FC(256 × M → 2)

Extras beyond the spec
    * Cosine-annealing LR with warm restarts (T0=10)
    * Label smoothing (ε=0.1) inside CrossEntropyLoss
    * Mixed-precision training (torch.amp) on CUDA
    * Gradient clipping (max_norm=1.0)
    * Per-epoch EarlyStopping (patience=15)
    * Confusion-matrix + per-class F1 printed at end of every validation epoch
    * TensorBoard SummaryWriter (optional — skipped gracefully if not installed)
    * Full reproducibility: seeds set for Python / NumPy / PyTorch / CUDA
    * CSV training log  (training_log.csv)
    * --resume flag to continue from a checkpoint

Usage
    python drishti_train.py
    python drishti_train.py --x X_train.npy --y y_train.npy --epochs 50
    python drishti_train.py --resume drishti_stgcn_best.pth
    python drishti_train.py --help
"""

# ─── stdlib ──────────────────────────────────────────────────────────────────
import os
import sys
import csv
import math
import time
import random
import argparse
import warnings
from pathlib import Path
from datetime import datetime

warnings.filterwarnings("ignore", category=UserWarning)

# ─── third-party ─────────────────────────────────────────────────────────────
import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
    from torch.cuda.amp import GradScaler, autocast
except ImportError:
    print("[FATAL] PyTorch not installed.  pip install torch torchvision")
    sys.exit(1)

try:
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import confusion_matrix, f1_score
except ImportError:
    print("[FATAL] scikit-learn not installed.  pip install scikit-learn")
    sys.exit(1)

try:
    from torch.utils.tensorboard import SummaryWriter
    TB_AVAILABLE = True
except ImportError:
    TB_AVAILABLE = False

try:
    from tqdm import tqdm
    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False


# ══════════════════════════════════════════════════════════════════════════════
#  HYPER-PARAMETERS  (all overridable via CLI)
# ══════════════════════════════════════════════════════════════════════════════

CFG = dict(
    # ── data ────────────────────────────────────────────────────────────────
    x_path        = "dataset/merged/X_train.npy",
    y_path        = "dataset/merged/y_train.npy",
    val_split     = 0.20,
    seed          = 42,

    # ── training ────────────────────────────────────────────────────────────
    epochs        = 50,
    batch_size    = 64,
    lr            = 1e-3,           # peak LR for Adam
    weight_decay  = 1e-4,
    grad_clip     = 1.0,
    label_smooth  = 0.1,

    # ── scheduler ───────────────────────────────────────────────────────────
    # CosineAnnealingWarmRestarts: restart every T0 epochs, double period each restart
    lr_T0         = 10,
    lr_T_mult     = 2,
    lr_eta_min    = 1e-6,

    # ── architecture ────────────────────────────────────────────────────────
    in_channels   = 3,              # x, y, conf
    num_frames    = 30,             # T
    num_joints    = 17,             # V  (COCO)
    num_persons   = 2,              # M
    num_classes   = 2,
    base_channels = 64,
    dropout       = 0.3,

    # ── early stopping ───────────────────────────────────────────────────────
    patience      = 15,

    # ── I/O ─────────────────────────────────────────────────────────────────
    checkpoint    = "models/drishti_stgcn_best.pth",
    log_csv       = "dataset/merged/training_log.csv",
    tb_dir        = "outputs/runs/drishti",
)


# ══════════════════════════════════════════════════════════════════════════════
#  REPRODUCIBILITY
# ══════════════════════════════════════════════════════════════════════════════

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # deterministic ops (slight speed cost — remove if bottlenecked)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


# ══════════════════════════════════════════════════════════════════════════════
#  COCO 17-KEYPOINT GRAPH
# ══════════════════════════════════════════════════════════════════════════════

class CocoGraph:
    """
    Builds the normalised adjacency matrix for COCO 17-joint skeleton.

    Joints
    ------
    0  Nose        1  L-Eye      2  R-Eye
    3  L-Ear       4  R-Ear      5  L-Shoulder
    6  R-Shoulder  7  L-Elbow    8  R-Elbow
    9  L-Wrist    10  R-Wrist   11  L-Hip
    12 R-Hip      13  L-Knee    14  R-Knee
    15 L-Ankle    16  R-Ankle

    Partitioning strategy: uniform (single adjacency matrix).
    For multi-scale ST-GCN you can extend to spatial-configuration partitioning.
    """

    EDGES = [
        # face
        (0, 1), (0, 2), (1, 3), (2, 4),
        # spine / torso
        (5, 6), (5, 11), (6, 12), (11, 12),
        # left arm
        (5, 7), (7, 9),
        # right arm
        (6, 8), (8, 10),
        # left leg
        (11, 13), (13, 15),
        # right leg
        (12, 14), (14, 16),
        # neck-ish connections (ear → shoulder)
        (3, 5), (4, 6),
    ]

    def __init__(self, num_joints: int = 17):
        self.num_joints = num_joints
        self.A = self._build()

    def _build(self) -> np.ndarray:
        V = self.num_joints
        A = np.zeros((V, V), dtype=np.float32)

        # add edges (undirected) + self-loops
        for i, j in self.EDGES:
            A[i, j] = 1.0
            A[j, i] = 1.0
        np.fill_diagonal(A, 1.0)

        # symmetric normalisation:  D^{-1/2} A D^{-1/2}
        D = np.diag(A.sum(axis=1) ** -0.5)
        A = D @ A @ D

        return A.astype(np.float32)

    def get_tensor(self, device: torch.device) -> torch.Tensor:
        return torch.from_numpy(self.A).to(device)


# ══════════════════════════════════════════════════════════════════════════════
#  BUILDING BLOCKS
# ══════════════════════════════════════════════════════════════════════════════

class SpatialGraphConv(nn.Module):
    """
    One spatial GCN layer.

    Input  : (N*M, C_in, T, V)
    Output : (N*M, C_out, T, V)

    Operation: H = relu(BN( A @ X @ W ))
      where A is the normalised adjacency (V×V) and W is learned (via Conv2d 1×1).
    """

    def __init__(self, in_channels: int, out_channels: int, A: torch.Tensor):
        super().__init__()
        self.register_buffer("A", A)                        # (V, V)
        self.conv  = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.bn    = nn.BatchNorm2d(out_channels)

        # learned edge importance weighting (Yan et al. 2018)
        self.edge_importance = nn.Parameter(torch.ones_like(A))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (NM, C, T, V)
        NM, C, T, V = x.shape
        A_hat = self.A * self.edge_importance         # element-wise mask

        # spatial aggregation: (NM, C, T, V) × (V, V) -> (NM, C, T, V)
        x = torch.einsum("nctv,vw->nctw", x, A_hat)
        x = self.conv(x)                              # pointwise transform
        x = self.bn(x)
        return x


class TemporalConv(nn.Module):
    """
    Temporal depthwise-separable convolution.

    kernel: (t_kernel × 1), causal-padded so T dimension is preserved.
    """

    def __init__(self, channels: int, t_kernel: int = 9, dropout: float = 0.3):
        super().__init__()
        pad = (t_kernel - 1) // 2
        self.conv    = nn.Conv2d(channels, channels,
                                 kernel_size=(t_kernel, 1),
                                 padding=(pad, 0),
                                 groups=channels)   # depthwise
        self.pw      = nn.Conv2d(channels, channels, kernel_size=1)  # pointwise
        self.bn      = nn.BatchNorm2d(channels)
        self.drop    = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.pw(x)
        x = self.bn(x)
        x = self.drop(x)
        return x


class STGCNBlock(nn.Module):
    """
    One ST-GCN block:
        Spatial GCN  →  ReLU  →  Temporal Conv  →  ReLU  +  residual
    """

    def __init__(
        self,
        in_channels:  int,
        out_channels: int,
        A:            torch.Tensor,
        t_kernel:     int   = 9,
        dropout:      float = 0.3,
        stride:       int   = 1,
    ):
        super().__init__()
        self.sgcn  = SpatialGraphConv(in_channels, out_channels, A)
        self.tcn   = TemporalConv(out_channels, t_kernel, dropout)
        self.relu  = nn.ReLU(inplace=True)

        # residual projection when channel size changes
        if in_channels != out_channels:
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.residual = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = self.residual(x)
        x   = self.relu(self.sgcn(x))
        x   = self.relu(self.tcn(x) + res)
        return x


# ══════════════════════════════════════════════════════════════════════════════
#  FULL ST-GCN MODEL
# ══════════════════════════════════════════════════════════════════════════════

class DrishtiSTGCN(nn.Module):
    """
    Input  : (N, C, T, V, M)  =  (batch, 3, 30, 17, 2)
    Output : (N, num_classes) =  (batch, 2)

    Pipeline
    --------
    1. Merge M (persons) into batch dim → (N*M, C, T, V)
    2. Input BN to normalise raw pixel coords / confidence
    3. 4 × STGCNBlock: 3→64→64→128→256
    4. Global Average Pool over (T, V) → (N*M, 256)
    5. Un-merge M → (N, 256*M)
    6. FC dropout → FC(256*M → num_classes)
    """

    def __init__(
        self,
        graph:        CocoGraph,
        in_channels:  int   = 3,
        base_channels:int   = 64,
        num_classes:  int   = 2,
        num_persons:  int   = 2,
        t_kernel:     int   = 9,
        dropout:      float = 0.3,
    ):
        super().__init__()
        self.M = num_persons
        A = graph.get_tensor(torch.device("cpu"))  # moved to device in forward

        self.input_bn = nn.BatchNorm1d(in_channels * 17 * num_persons)  # normalise input

        C = base_channels
        self.blocks = nn.ModuleList([
            STGCNBlock(in_channels, C,    A, t_kernel, dropout),   # 3  → 64
            STGCNBlock(C,           C,    A, t_kernel, dropout),   # 64 → 64
            STGCNBlock(C,           C*2,  A, t_kernel, dropout),   # 64 → 128
            STGCNBlock(C*2,         C*4,  A, t_kernel, dropout),   # 128→ 256
        ])

        self.gap     = nn.AdaptiveAvgPool2d((1, 1))    # (NM, 256, T, V) → (NM, 256, 1, 1)
        self.drop_fc = nn.Dropout(dropout)
        self.fc      = nn.Linear(C * 4 * num_persons, num_classes)

    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, C, T, V, M)
        N, C, T, V, M = x.shape

        # ── input BatchNorm ────────────────────────────────────────────
        # flatten to (N, C*V*M) → BN → restore
        x_bn = x.permute(0, 1, 3, 4, 2)               # (N, C, V, M, T)
        x_bn = x_bn.reshape(N, C * V * M, T)           # (N, C*V*M, T)
        # BN1d expects (N, C, L)
        x_bn = self.input_bn(x_bn.permute(0, 1, 2).reshape(N, C * V * M, T))
        # restore original layout
        x = x_bn.reshape(N, C, V, M, T).permute(0, 1, 4, 2, 3)  # (N, C, T, V, M)

        # ── merge M into batch ─────────────────────────────────────────
        x = x.permute(0, 4, 1, 2, 3)                  # (N, M, C, T, V)
        x = x.reshape(N * M, C, T, V)                 # (NM, C, T, V)

        # ── ST-GCN blocks ──────────────────────────────────────────────
        for block in self.blocks:
            x = block(x)                               # (NM, C_out, T, V)

        # ── global average pool ────────────────────────────────────────
        x = self.gap(x)                                # (NM, 256, 1, 1)
        x = x.reshape(N, M, -1)                        # (N, M, 256)
        x = x.reshape(N, -1)                           # (N, M*256)

        # ── classifier ────────────────────────────────────────────────
        x = self.drop_fc(x)
        x = self.fc(x)                                 # (N, 2)
        return x


# ══════════════════════════════════════════════════════════════════════════════
#  DATA UTILITIES
# ══════════════════════════════════════════════════════════════════════════════

def load_data(x_path: str, y_path: str):
    print(f"  Loading X : {x_path}")
    X = np.load(x_path, allow_pickle=False).astype(np.float32)
    print(f"  Loading y : {y_path}")
    y = np.load(y_path, allow_pickle=False).astype(np.int64)
    print(f"  X shape   : {X.shape}  dtype={X.dtype}")
    print(f"  y shape   : {y.shape}  dtype={y.dtype}")

    # handle shape (N,3,30,17,2) — the expected layout
    if X.ndim != 5 or X.shape[1:] != (3, 30, 17, 2):
        raise ValueError(
            f"Unexpected X shape {X.shape}. Expected (N, 3, 30, 17, 2)."
        )

    unique, counts = np.unique(y, return_counts=True)
    print(f"  Class dist: { {int(u): int(c) for u, c in zip(unique, counts)} }")
    return X, y


def make_loaders(X, y, val_split, batch_size, seed):
    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y,
        test_size    = val_split,
        random_state = seed,
        stratify     = y,        # preserve class balance in both splits
    )
    print(f"\n  Train  : {len(X_tr)} samples")
    print(f"  Val    : {len(X_val)} samples")

    # ── balanced sampler for training (handles class imbalance) ─────────────
    cls_counts  = np.bincount(y_tr)
    weights     = 1.0 / cls_counts[y_tr]
    sampler     = WeightedRandomSampler(
        weights      = torch.from_numpy(weights).float(),
        num_samples  = len(y_tr),
        replacement  = True,
    )

    def to_dataset(X_arr, y_arr):
        Xt = torch.from_numpy(X_arr)
        yt = torch.from_numpy(y_arr)
        return TensorDataset(Xt, yt)

    train_ds = to_dataset(X_tr,  y_tr)
    val_ds   = to_dataset(X_val, y_val)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size,
        sampler     = sampler,
        num_workers = 0,   # set >0 on Linux for faster data loading
        pin_memory  = True,
    )
    val_loader = DataLoader(
        val_ds,   batch_size=batch_size,
        shuffle     = False,
        num_workers = 0,
        pin_memory  = True,
    )
    return train_loader, val_loader


# ══════════════════════════════════════════════════════════════════════════════
#  TRAINING UTILITIES
# ══════════════════════════════════════════════════════════════════════════════

class EarlyStopping:
    def __init__(self, patience: int = 15, min_delta: float = 1e-4):
        self.patience   = patience
        self.min_delta  = min_delta
        self.best       = -np.inf
        self.counter    = 0
        self.triggered  = False

    def step(self, val_acc: float) -> bool:
        if val_acc > self.best + self.min_delta:
            self.best    = val_acc
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.triggered = True
        return self.triggered


class CsvLogger:
    FIELDS = ["epoch", "train_loss", "train_acc",
              "val_loss", "val_acc", "lr", "elapsed_s"]

    def __init__(self, path: str):
        self.path = path
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            csv.DictWriter(f, fieldnames=self.FIELDS).writeheader()

    def write(self, **kwargs):
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=self.FIELDS).writerow(kwargs)


def run_epoch(model, loader, criterion, optimizer, scaler, device, train: bool):
    model.train() if train else model.eval()
    total_loss = 0.0
    correct    = 0
    total      = 0

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(device, non_blocking=True)
            y_batch = y_batch.to(device, non_blocking=True)

            with autocast(enabled=(scaler is not None)):
                logits = model(X_batch)
                loss   = criterion(logits, y_batch)

            if train:
                optimizer.zero_grad(set_to_none=True)
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(),
                                             max_norm=CFG["grad_clip"])
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(),
                                             max_norm=CFG["grad_clip"])
                    optimizer.step()

            bs          = y_batch.size(0)
            total_loss += loss.item() * bs
            correct    += (logits.argmax(1) == y_batch).sum().item()
            total      += bs

    return total_loss / total, correct / total


def val_metrics(model, loader, device):
    """Return (loss, acc, cm, f1_per_class) over the full validation set."""
    model.eval()
    all_preds, all_labels = [], []
    total_loss = 0.0
    criterion  = nn.CrossEntropyLoss()

    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(device, non_blocking=True)
            y_batch = y_batch.to(device, non_blocking=True)
            logits  = model(X_batch)
            loss    = criterion(logits, y_batch)
            total_loss += loss.item() * y_batch.size(0)
            preds = logits.argmax(1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(y_batch.cpu().numpy())

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)
    loss       = total_loss / len(all_labels)
    acc        = (all_preds == all_labels).mean()
    cm         = confusion_matrix(all_labels, all_preds)
    f1         = f1_score(all_labels, all_preds, average=None, zero_division=0)
    return loss, acc, cm, f1


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN TRAINING LOOP
# ══════════════════════════════════════════════════════════════════════════════

def train(cfg: dict):
    set_seed(cfg["seed"])

    # ── device ──────────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        gpu = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory // (1024**2)
        print(f"\n  Device : {gpu}  ({vram} MB VRAM)")
    else:
        print("\n  Device : CPU  (no CUDA GPU found)")

    use_amp = device.type == "cuda"
    scaler  = GradScaler() if use_amp else None

    # ── data ────────────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  DRISHTI — Data Loading")
    print(f"{'='*60}")
    X, y = load_data(cfg["x_path"], cfg["y_path"])
    train_loader, val_loader = make_loaders(
        X, y, cfg["val_split"], cfg["batch_size"], cfg["seed"]
    )

    # ── graph & model ────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  DRISHTI — Model Setup")
    print(f"{'='*60}")
    graph = CocoGraph(cfg["num_joints"])
    model = DrishtiSTGCN(
        graph         = graph,
        in_channels   = cfg["in_channels"],
        base_channels = cfg["base_channels"],
        num_classes   = cfg["num_classes"],
        num_persons   = cfg["num_persons"],
        dropout       = cfg["dropout"],
    ).to(device)

    # move adjacency buffers to the correct device
    for module in model.modules():
        if hasattr(module, "A"):
            module.A = module.A.to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Trainable parameters : {n_params:,}")
    print(f"  AMP (mixed precision): {use_amp}")

    # ── loss, optimiser, scheduler ───────────────────────────────────────────
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg["label_smooth"])
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr           = cfg["lr"],
        weight_decay = cfg["weight_decay"],
        betas        = (0.9, 0.999),
        eps          = 1e-8,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer,
        T_0    = cfg["lr_T0"],
        T_mult = cfg["lr_T_mult"],
        eta_min= cfg["lr_eta_min"],
    )

    # ── optionally resume ────────────────────────────────────────────────────
    start_epoch  = 1
    best_val_acc = 0.0
    if cfg.get("resume") and Path(cfg["resume"]).exists():
        ckpt = torch.load(cfg["resume"], map_location=device)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optim_state"])
        scheduler.load_state_dict(ckpt["sched_state"])
        start_epoch  = ckpt["epoch"] + 1
        best_val_acc = ckpt["best_val_acc"]
        print(f"  Resumed from epoch {ckpt['epoch']}  "
              f"(best val acc = {best_val_acc:.4f})")

    # ── tensorboard ─────────────────────────────────────────────────────────
    writer = None
    if TB_AVAILABLE:
        writer = SummaryWriter(cfg["tb_dir"])
        print(f"  TensorBoard logs : {cfg['tb_dir']}")
    else:
        print("  TensorBoard not available (pip install tensorboard to enable)")

    # ── csv logger ───────────────────────────────────────────────────────────
    csv_log = CsvLogger(cfg["log_csv"])

    # ── early stopping ───────────────────────────────────────────────────────
    stopper = EarlyStopping(patience=cfg["patience"])

    # ── training header ──────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  DRISHTI — Training")
    print(f"{'='*60}")
    print(f"  Epochs     : {cfg['epochs']}")
    print(f"  Batch size : {cfg['batch_size']}")
    print(f"  Peak LR    : {cfg['lr']}")
    print(f"  Patience   : {cfg['patience']}")
    print(f"  Checkpoint : {cfg['checkpoint']}")
    print(f"{'─'*60}")
    header = (f"{'Epoch':>6}  {'T-Loss':>8}  {'T-Acc':>7}  "
              f"{'V-Loss':>8}  {'V-Acc':>7}  {'LR':>9}  {'Time':>6}")
    print(header)
    print(f"{'─'*60}")

    wall_start = time.perf_counter()

    for epoch in range(start_epoch, cfg["epochs"] + 1):
        t0 = time.perf_counter()

        # ── train ─────────────────────────────────────────────────────────
        train_loss, train_acc = run_epoch(
            model, train_loader, criterion, optimizer, scaler, device, train=True
        )

        # ── validate ──────────────────────────────────────────────────────
        val_loss, val_acc, cm, f1 = val_metrics(model, val_loader, device)

        # ── scheduler step ────────────────────────────────────────────────
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]

        elapsed = time.perf_counter() - t0

        # ── print row ─────────────────────────────────────────────────────
        improved = "*" if val_acc > best_val_acc else " "
        print(
            f"{epoch:>6}{improved}  "
            f"{train_loss:>8.4f}  {train_acc*100:>6.2f}%  "
            f"{val_loss:>8.4f}  {val_acc*100:>6.2f}%  "
            f"{current_lr:>9.2e}  {elapsed:>5.1f}s"
        )

        # every 5 epochs print the confusion matrix + per-class F1
        if epoch % 5 == 0 or val_acc > best_val_acc:
            print(f"\n    Confusion Matrix (rows=true, cols=pred):")
            print(f"    {cm}")
            labels = ["normal", "violence"]
            for i, (lbl, fi) in enumerate(zip(labels, f1)):
                print(f"    F1[{lbl}] = {fi:.4f}")
            print()

        # ── tensorboard ──────────────────────────────────────────────────
        if writer:
            writer.add_scalars("Loss",     {"train": train_loss, "val": val_loss},  epoch)
            writer.add_scalars("Accuracy", {"train": train_acc,  "val": val_acc},   epoch)
            writer.add_scalar ("LR",       current_lr, epoch)
            writer.add_scalar ("F1/normal",   f1[0], epoch)
            writer.add_scalar ("F1/violence", f1[1], epoch)

        # ── csv log ───────────────────────────────────────────────────────
        csv_log.write(
            epoch     = epoch,
            train_loss= round(train_loss, 6),
            train_acc = round(train_acc,  6),
            val_loss  = round(val_loss,   6),
            val_acc   = round(val_acc,    6),
            lr        = round(current_lr, 8),
            elapsed_s = round(elapsed,    2),
        )

        # ── checkpoint ───────────────────────────────────────────────────
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "epoch":         epoch,
                    "model_state":   model.state_dict(),
                    "optim_state":   optimizer.state_dict(),
                    "sched_state":   scheduler.state_dict(),
                    "best_val_acc":  best_val_acc,
                    "cfg":           cfg,
                },
                cfg["checkpoint"],
            )

        # ── early stopping ────────────────────────────────────────────────
        if stopper.step(val_acc):
            print(f"\n  [EarlyStopping] No improvement for {cfg['patience']} epochs. Stopping.")
            break

    # ── final summary ────────────────────────────────────────────────────────
    total_time = time.perf_counter() - wall_start
    print(f"\n{'='*60}")
    print(f"  DRISHTI — Training Complete")
    print(f"{'='*60}")
    print(f"  Best Val Accuracy : {best_val_acc*100:.2f}%")
    print(f"  Checkpoint saved  : {cfg['checkpoint']}")
    print(f"  CSV log           : {cfg['log_csv']}")
    print(f"  Total wall time   : {total_time:.1f}s  ({total_time/60:.1f} min)")
    print(f"{'='*60}\n")

    if writer:
        writer.close()

    return best_val_acc


# ══════════════════════════════════════════════════════════════════════════════
#  ARGUMENT PARSER
# ══════════════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(
        description="Drishti — ST-GCN trainer for violence detection",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python drishti_train.py
  python drishti_train.py --x X_train.npy --y y_train.npy --epochs 50
  python drishti_train.py --batch 128 --lr 5e-4 --dropout 0.4
  python drishti_train.py --resume drishti_stgcn_best.pth
        """,
    )
    p.add_argument("--x",         default=CFG["x_path"],       help="Path to X_train.npy")
    p.add_argument("--y",         default=CFG["y_path"],       help="Path to y_train.npy")
    p.add_argument("--epochs",    type=int,   default=CFG["epochs"])
    p.add_argument("--batch",     type=int,   default=CFG["batch_size"])
    p.add_argument("--lr",        type=float, default=CFG["lr"])
    p.add_argument("--dropout",   type=float, default=CFG["dropout"])
    p.add_argument("--patience",  type=int,   default=CFG["patience"])
    p.add_argument("--wd",        type=float, default=CFG["weight_decay"],
                   help="Weight decay (L2 regularisation)")
    p.add_argument("--seed",      type=int,   default=CFG["seed"])
    p.add_argument("--checkpoint",default=CFG["checkpoint"])
    p.add_argument("--resume",    default=None,
                   help="Path to a checkpoint .pth to resume training from")
    return p.parse_args()


# ══════════════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    args = parse_args()

    # merge CLI args into CFG
    CFG.update(dict(
        x_path       = args.x,
        y_path       = args.y,
        epochs       = args.epochs,
        batch_size   = args.batch,
        lr           = args.lr,
        dropout      = args.dropout,
        patience     = args.patience,
        weight_decay = args.wd,
        seed         = args.seed,
        checkpoint   = args.checkpoint,
        resume       = args.resume,
    ))

    train(CFG)