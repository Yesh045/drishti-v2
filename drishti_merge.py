"""
╔══════════════════════════════════════════════════════════════════════════════╗
║          DRISHTI — Master Dataset Builder                                   ║
║          .npy skeleton files  →  X_train.npy + y_train.npy                 ║
╚══════════════════════════════════════════════════════════════════════════════╝

Merges thousands of per-video .npy tensors (each shape: N, 3, 30, 17, 2)
into two master arrays ready for ST-GCN training:
    X_train : (total_sequences, 3, 30, 17, 2)
    y_train : (total_sequences,)   — 0=normal, 1=violence

Usage:
  python drishti_merge.py
  python drishti_merge.py --input extracted_features --output dataset/merged
  python drishti_merge.py --input extracted_features --output dataset/merged --dry-run
  python drishti_merge.py --help
"""

import os
import sys
import csv
import time
import logging
import argparse
from pathlib import Path
from datetime import datetime

import numpy as np

try:
    from tqdm import tqdm
    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False
    print("[WARN] tqdm not installed. Run: pip install tqdm")


# ══════════════════════════════════════════════════════════════════════════════
#  CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════

DEFAULT_INPUT_DIR  = "extracted_features"
DEFAULT_OUTPUT_DIR = "dataset/merged"

# Class folder name → integer label mapping
CLASS_MAP = {
    "normal":   0,
    "violence": 1,
}

# Expected shape of dims [1:] for every loaded array
EXPECTED_TRAILING = (3, 30, 17, 2)   # (C, T, V, M)

# Missing-value strategy for NaN/Inf inside valid arrays:
#   "zero"  → replace with 0.0  (safe default for ST-GCN)
#   "mean"  → replace NaN with per-channel mean, Inf with 0.0
#   "skip"  → skip the entire file if any NaN/Inf found
NAN_STRATEGY = "zero"

LOG_FILE   = "merge_log.csv"
LOG_FIELDS = [
    "timestamp", "class", "filename",
    "status",           # loaded | skipped_shape | skipped_empty | skipped_nan | failed
    "sequences",        # N sequences in this file
    "nan_count",        # number of NaN/Inf cells found (before fixing)
    "error_msg",
]


# ══════════════════════════════════════════════════════════════════════════════
#  LOGGING
# ══════════════════════════════════════════════════════════════════════════════

def setup_logger(verbose: bool = False) -> logging.Logger:
    logger = logging.getLogger("drishti.merge")
    logger.setLevel(logging.DEBUG if verbose else logging.INFO)
    if not logger.handlers:
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(logging.Formatter(
            "[%(asctime)s] [%(levelname)s] %(message)s", datefmt="%H:%M:%S"
        ))
        logger.addHandler(h)
    return logger

logger = setup_logger()


# ══════════════════════════════════════════════════════════════════════════════
#  AUDIT LOG
# ══════════════════════════════════════════════════════════════════════════════

class AuditLog:
    def __init__(self, path: str):
        self.path = path
        if not Path(path).exists():
            # utf-8-sig writes a BOM so Excel on Windows opens it correctly
            with open(path, "w", newline="", encoding="utf-8-sig") as f:
                csv.DictWriter(f, fieldnames=LOG_FIELDS).writeheader()

    def write(self, **kwargs):
        row = {k: kwargs.get(k, "") for k in LOG_FIELDS}
        row["timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        # ascii-escape any character the caller didn't sanitise, then write utf-8
        # so a filename like "║abc╠.npy" is preserved faithfully in the CSV
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=LOG_FIELDS).writerow(row)


# ══════════════════════════════════════════════════════════════════════════════
#  MISSING VALUE HANDLER
# ══════════════════════════════════════════════════════════════════════════════

def handle_nan_inf(arr: np.ndarray, strategy: str, filename: str) -> tuple:
    """
    Detect and handle NaN / Inf values in a loaded array.

    Returns:
        (cleaned_array, nan_count)   where nan_count > 0 means issues were found.
        Returns (None, nan_count)    if strategy == 'skip' and issues exist.
    """
    # combined mask: True wherever value is NaN or infinite
    bad_mask  = ~np.isfinite(arr)
    nan_count = int(bad_mask.sum())

    if nan_count == 0:
        return arr, 0

    pct = 100.0 * nan_count / arr.size
    logger.debug(
        f"    [NaN/Inf] {filename}: {nan_count} bad cells ({pct:.2f}%)  "
        f"strategy='{strategy}'"
    )

    if strategy == "skip":
        return None, nan_count

    if strategy == "zero":
        arr = arr.copy()
        arr[bad_mask] = 0.0
        return arr, nan_count

    if strategy == "mean":
        arr = arr.copy()
        # replace Inf first, then NaN with channel means
        arr[np.isinf(arr)] = 0.0
        for c in range(arr.shape[1]):          # iterate over C dimension
            channel = arr[:, c, ...]
            channel_mean = np.nanmean(channel)
            if np.isnan(channel_mean):
                channel_mean = 0.0
            channel[np.isnan(channel)] = channel_mean
            arr[:, c, ...] = channel
        return arr, nan_count

    # fallback
    arr = arr.copy()
    arr[bad_mask] = 0.0
    return arr, nan_count


# ══════════════════════════════════════════════════════════════════════════════
#  LOAD & VALIDATE A SINGLE .NPY FILE
# ══════════════════════════════════════════════════════════════════════════════

def load_and_validate(
    file_path:    Path,
    label:        int,
    nan_strategy: str,
    verbose:      bool,
) -> tuple:
    """
    Load one .npy file and run all validation checks.

    Returns:
        (data, label_array, status, sequences, nan_count, error_msg)
        data is None on any failure.
    """
    # ── 1. load ─────────────────────────────────────────────────────────────
    try:
        data = np.load(str(file_path), allow_pickle=False)
    except Exception as exc:
        return None, None, "failed", 0, 0, str(exc)

    # ── 2. empty array ──────────────────────────────────────────────────────────────────────────
    if data.size == 0:
        return None, None, "skipped_empty", 0, 0, "empty array"

    # ── 3. shape normalisation ──────────────────────────────────────────────────────────
    # The extraction script saves ONE sequence per file -> shape (3, 30, 17, 2).
    # A batched file saves N sequences per file        -> shape (N, 3, 30, 17, 2).
    # Both are valid; normalise the 4-D case to 5-D so the rest of the
    # pipeline is fully shape-agnostic.
    if data.ndim == 4 and data.shape == EXPECTED_TRAILING:
        data = data[np.newaxis, ...]          # (1, 3, 30, 17, 2)
    elif data.ndim == 5:
        pass                                  # already batched
    else:
        msg = (
            f"unrecognised shape {data.shape}. "
            f"Expected {EXPECTED_TRAILING} (4-D) or (N,)+{EXPECTED_TRAILING} (5-D)."
        )
        return None, None, "skipped_shape", 0, 0, msg

    # ── 4. trailing shape check (guaranteed 5-D at this point) ────────────────────
    if data.shape[1:] != EXPECTED_TRAILING:
        msg = f"trailing shape {data.shape[1:]} != {EXPECTED_TRAILING}"
        return None, None, "skipped_shape", 0, 0, msg

    # ── 5. dtype normalisation (cast to float32 if needed) ──────────────────
    if data.dtype != np.float32:
        data = data.astype(np.float32)

    # ── 6. NaN / Inf handling ────────────────────────────────────────────────
    data, nan_count = handle_nan_inf(data, nan_strategy, file_path.name)
    if data is None:
        msg = f"NaN/Inf found ({nan_count} cells), skipped per strategy='skip'"
        return None, None, "skipped_nan", 0, nan_count, msg

    # ── 7. value range sanity (warn only, don't skip) ───────────────────────
    if verbose:
        x_min, x_max = float(data.min()), float(data.max())
        if x_max > 5000 or x_min < -1:
            logger.debug(
                f"    [RANGE WARN] {file_path.name}  "
                f"min={x_min:.1f}  max={x_max:.1f}  "
                f"(pixel coords — consider normalising before training)"
            )

    n_seq        = data.shape[0]
    labels_array = np.full(n_seq, label, dtype=np.int64)

    return data, labels_array, "loaded", n_seq, nan_count, ""


# ══════════════════════════════════════════════════════════════════════════════
#  PROCESS ONE CLASS FOLDER
# ══════════════════════════════════════════════════════════════════════════════

def process_class(
    class_dir:    Path,
    label:        int,
    audit:        AuditLog,
    nan_strategy: str,
    dry_run:      bool,
    verbose:      bool,
) -> tuple:
    """
    Load and validate all .npy files from one class subfolder.

    Returns:
        (X_list, y_list, stats_dict)
        X_list : list of ndarray each (N, 3, 30, 17, 2)
        y_list : list of ndarray each (N,)
    """
    npy_files = sorted(class_dir.glob("*.npy"))
    if not npy_files:
        logger.warning(f"  No .npy files found in: {class_dir}")
        return [], [], {}

    logger.info(f"\n  Class '{class_dir.name}' (label={label})  |  {len(npy_files)} files")

    X_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []

    stats = dict(
        total=len(npy_files),
        loaded=0, skipped_shape=0, skipped_empty=0,
        skipped_nan=0, failed=0,
        total_sequences=0, total_nan_cells=0,
    )

    if dry_run:
        logger.info(f"    [DRY-RUN] Would process {len(npy_files)} files.")
        return [], [], stats

    iterator = (
        tqdm(npy_files, desc=f"  {class_dir.name}", unit="file", leave=True)
        if TQDM_AVAILABLE else npy_files
    )

    for fpath in iterator:
        data, labels_arr, status, n_seq, nan_count, err_msg = load_and_validate(
            file_path    = fpath,
            label        = label,
            nan_strategy = nan_strategy,
            verbose      = verbose,
        )

        audit.write(
            **{
                "class":    class_dir.name,
                "filename": fpath.name,
                "status":   status,
                "sequences": n_seq,
                "nan_count": nan_count,
                "error_msg": err_msg,
            }
        )

        if status == "loaded":
            X_list.append(data)
            y_list.append(labels_arr)
            stats["loaded"]          += 1
            stats["total_sequences"] += n_seq
            stats["total_nan_cells"] += nan_count
        else:
            stats[status] = stats.get(status, 0) + 1
            if status == "failed":
                logger.warning(f"    [FAIL]  {fpath.name}: {err_msg}")
            elif status == "skipped_shape":
                logger.warning(f"    [SHAPE] {fpath.name}: {err_msg}")
            elif verbose:
                logger.debug(f"    [{status.upper()}] {fpath.name}")

    return X_list, y_list, stats


# ══════════════════════════════════════════════════════════════════════════════
#  DATASET DISCOVERY
# ══════════════════════════════════════════════════════════════════════════════

def discover_classes(input_dir: Path) -> list:
    """
    Find class subfolders that match CLASS_MAP keys.
    Exits if none found.
    """
    if not input_dir.exists():
        logger.error(f"Input directory not found: {input_dir}")
        sys.exit(1)

    found = []
    for name, label in CLASS_MAP.items():
        d = input_dir / name
        if d.is_dir():
            count = len(list(d.glob("*.npy")))
            found.append((d, label, count))
        else:
            logger.warning(f"  Class folder not found, skipping: {d}")

    if not found:
        logger.error(
            f"No class folders ({list(CLASS_MAP.keys())}) found in: {input_dir}"
        )
        sys.exit(1)

    logger.info(f"\n{'='*60}")
    logger.info(f"  DRISHTI — Master Dataset Builder")
    logger.info(f"{'='*60}")
    logger.info(f"  Input  : {input_dir.resolve()}")
    for d, label, count in found:
        logger.info(f"    * {d.name:<12}  label={label}  {count} files")
    logger.info(f"  Expected shape per file : (N,) + {EXPECTED_TRAILING}")
    logger.info(f"  NaN strategy            : '{NAN_STRATEGY}'")
    logger.info(f"{'='*60}\n")

    return found


# ══════════════════════════════════════════════════════════════════════════════
#  ARGUMENT PARSER
# ══════════════════════════════════════════════════════════════════════════════

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Drishti — merge extracted .npy skeletons into master training arrays",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python drishti_merge.py
  python drishti_merge.py --input extracted_features --output dataset/merged
  python drishti_merge.py --nan-strategy mean --verbose
  python drishti_merge.py --dry-run
        """,
    )
    p.add_argument("--input",        default=DEFAULT_INPUT_DIR,
                   help=f"Base dir with 'normal/' and 'violence/' subfolders (default: {DEFAULT_INPUT_DIR})")
    p.add_argument("--output",       default=DEFAULT_OUTPUT_DIR,
                   help=f"Output directory for X_train.npy / y_train.npy   (default: {DEFAULT_OUTPUT_DIR})")
    p.add_argument("--nan-strategy", default=NAN_STRATEGY,
                   choices=["zero", "mean", "skip"],
                   help="How to handle NaN/Inf cells (default: zero)")
    p.add_argument("--log",          default=LOG_FILE,
                   help=f"CSV audit log path (default: {LOG_FILE})")
    p.add_argument("--dry-run",      action="store_true",
                   help="Scan and report without loading any data")
    p.add_argument("--verbose",      action="store_true",
                   help="Print per-file debug info")
    return p.parse_args()


# ══════════════════════════════════════════════════════════════════════════════
#  SUMMARY PRINTER
# ══════════════════════════════════════════════════════════════════════════════

def print_summary(
    class_stats:  list,
    X:            np.ndarray,
    y:            np.ndarray,
    output_dir:   Path,
    elapsed:      float,
    log_path:     str,
):
    sep = "=" * 60
    logger.info(f"\n{sep}")
    logger.info(f"  DRISHTI — Merge Complete")
    logger.info(f"{sep}")

    total_files = total_loaded = total_skipped = total_failed = 0
    for class_name, stats in class_stats:
        n_skip = (
            stats.get("skipped_shape", 0)
            + stats.get("skipped_empty", 0)
            + stats.get("skipped_nan",  0)
        )
        total_files   += stats.get("total",  0)
        total_loaded  += stats.get("loaded", 0)
        total_skipped += n_skip
        total_failed  += stats.get("failed", 0)

        logger.info(f"  Class '{class_name}':")
        logger.info(f"    Total files    : {stats.get('total', 0)}")
        logger.info(f"    Loaded OK      : {stats.get('loaded', 0)}")
        logger.info(f"    Skipped shape  : {stats.get('skipped_shape', 0)}")
        logger.info(f"    Skipped empty  : {stats.get('skipped_empty', 0)}")
        logger.info(f"    Skipped NaN    : {stats.get('skipped_nan', 0)}")
        logger.info(f"    Failed (IO)    : {stats.get('failed', 0)}")
        logger.info(f"    Sequences      : {stats.get('total_sequences', 0)}")
        if stats.get("total_nan_cells", 0) > 0:
            logger.info(f"    NaN/Inf fixed  : {stats['total_nan_cells']} cells")
        logger.info(f"  {'─'*40}")

    logger.info(f"  TOTALS")
    logger.info(f"    All files      : {total_files}")
    logger.info(f"    Loaded         : {total_loaded}")
    logger.info(f"    Skipped        : {total_skipped}")
    logger.info(f"    Failed         : {total_failed}")
    logger.info(f"  {'─'*40}")

    if X is not None:
        # class distribution
        unique, counts = np.unique(y, return_counts=True)
        dist = {int(u): int(c) for u, c in zip(unique, counts)}
        logger.info(f"  X_train shape  : {X.shape}  dtype={X.dtype}")
        logger.info(f"  y_train shape  : {y.shape}  dtype={y.dtype}")
        logger.info(f"  Class balance  : {dist}")

        # memory footprint
        x_mb = X.nbytes / (1024 ** 2)
        y_mb = y.nbytes / (1024 ** 2)
        logger.info(f"  Memory (X)     : {x_mb:.1f} MB")
        logger.info(f"  Memory (y)     : {y_mb:.2f} MB")

    logger.info(f"  Wall time      : {elapsed:.1f}s  ({elapsed/60:.1f} min)")
    logger.info(f"  Output dir     : {output_dir.resolve()}")
    logger.info(f"  Audit log      : {Path(log_path).resolve()}")
    logger.info(f"{sep}\n")


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    args = parse_args()

    global NAN_STRATEGY
    NAN_STRATEGY = args.nan_strategy

    if args.verbose:
        logger.setLevel(logging.DEBUG)

    input_dir  = Path(args.input)
    output_dir = Path(args.output)

    # discover class folders
    class_entries = discover_classes(input_dir)

    if args.dry_run:
        logger.info("[DRY-RUN] Exiting without loading data.")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    audit = AuditLog(args.log)

    # ── accumulate all data into Python lists (no np.append in loop) ─────────
    X_all: list[np.ndarray] = []
    y_all: list[np.ndarray] = []
    class_stats = []

    wall_start = time.perf_counter()

    for class_dir, label, _ in class_entries:
        X_list, y_list, stats = process_class(
            class_dir    = class_dir,
            label        = label,
            audit        = audit,
            nan_strategy = args.nan_strategy,
            dry_run      = args.dry_run,
            verbose      = args.verbose,
        )
        X_all.extend(X_list)
        y_all.extend(y_list)
        class_stats.append((class_dir.name, stats))

    # ── single concatenation pass (memory-safe) ───────────────────────────────
    if not X_all:
        logger.error("No valid data loaded. Check your input directory and file shapes.")
        sys.exit(1)

    logger.info("\n  Concatenating arrays ...")
    X_train = np.concatenate(X_all, axis=0)   # (total_seq, 3, 30, 17, 2)
    y_train = np.concatenate(y_all, axis=0)   # (total_seq,)

    # free the list memory immediately
    del X_all, y_all

    # ── save ──────────────────────────────────────────────────────────────────
    x_path = output_dir / "X_train.npy"
    y_path = output_dir / "y_train.npy"

    logger.info(f"  Saving X_train → {x_path}")
    np.save(str(x_path), X_train)

    logger.info(f"  Saving y_train → {y_path}")
    np.save(str(y_path), y_train)

    elapsed = time.perf_counter() - wall_start

    # ── final summary ─────────────────────────────────────────────────────────
    print_summary(
        class_stats = class_stats,
        X           = X_train,
        y           = y_train,
        output_dir  = output_dir,
        elapsed     = elapsed,
        log_path    = args.log,
    )


if __name__ == "__main__":
    main()
