"""
02_preprocess.py — PTB-XL data loading, label extraction, and dataset verification

This script:
  1. Loads ptbxl_database.csv
  2. Extracts 5-class superclass labels using scp_statements.csv
  3. Verifies the 10-fold split (folds 1-8 train, 9 val, 10 test)
  4. Generates dataset statistics and class distribution plots
  5. Creates a PyTorch Dataset class ready for training

Run: python scripts/02_preprocess.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import ast
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from collections import Counter
import wfdb

from config import (
    DATA_DIR, DATABASE_CSV, SCP_STATEMENTS, RECORDS_100HZ,
    CLASSES, TRAIN_FOLDS, VAL_FOLD, TEST_FOLD,
    SAMPLING_RATE, SIGNAL_LENGTH, NUM_LEADS, RESULTS_DIR
)


# ─────────────────────────────────────────────────────────────────────────────
def load_raw_data(sampling_rate: int = 100) -> tuple[pd.DataFrame, np.ndarray]:
    """Load ptbxl_database.csv and corresponding waveform signals."""
    
    print(f"[1/4] Loading database from {DATABASE_CSV}")
    df = pd.read_csv(DATABASE_CSV, index_col="ecg_id")
    df.scp_codes = df.scp_codes.apply(ast.literal_eval)
    
    print(f"      Found {len(df):,} ECG records")
    
    # Load waveforms
    print(f"[2/4] Loading {sampling_rate}Hz waveforms...")
    signals = load_signals(df, sampling_rate)
    print(f"      Signals shape: {signals.shape}  (N, leads, samples)")
    
    return df, signals


def load_signals(df: pd.DataFrame, sampling_rate: int) -> np.ndarray:
    """Load ECG signal arrays from wfdb files."""
    signals = []
    
    for i, (_, row) in enumerate(df.iterrows()):
        if sampling_rate == 100:
            filename = DATA_DIR / row.filename_lr  # 100Hz = "low rate"
        else:
            filename = DATA_DIR / row.filename_hr  # 500Hz = "high rate"
        
        try:
            signal, _ = wfdb.rdsamp(str(filename))
            signals.append(signal.T)  # Shape: (12, 1000)
        except Exception as e:
            print(f"  WARNING: Could not load record {i}: {e}")
            signals.append(np.zeros((NUM_LEADS, SIGNAL_LENGTH)))
        
        if (i + 1) % 2000 == 0:
            print(f"      Loaded {i+1:,}/{len(df):,} signals...")
    
    return np.array(signals, dtype=np.float32)


def aggregate_diagnostic_labels(df: pd.DataFrame) -> pd.DataFrame:
    """
    Map scp_codes to 5 superclass labels using scp_statements.csv.
    Each record gets a binary vector of length 5.
    """
    print("[3/4] Extracting diagnostic superclass labels...")
    
    scp_df = pd.read_csv(SCP_STATEMENTS, index_col=0)
    scp_diagnostic = scp_df[scp_df.diagnostic == 1]  # Only diagnostic codes
    
    def get_superclass(scp_codes: dict) -> dict:
        """Return dict with superclass -> max_likelihood for a record."""
        result = {cls: 0 for cls in CLASSES}
        for code, likelihood in scp_codes.items():
            if code in scp_diagnostic.index:
                superclass = scp_diagnostic.loc[code, "diagnostic_class"]
                if superclass in result:
                    result[superclass] = max(result[superclass], likelihood)
        return result
    
    # Extract superclass probabilities
    superclass_data = df.scp_codes.apply(get_superclass).apply(pd.Series)
    
    # Binarize: label = 1 if likelihood >= 50 (as per PTB-XL paper convention)
    df_labels = (superclass_data >= 50).astype(int)
    
    # Concatenate to main df
    df = pd.concat([df, df_labels], axis=1)
    
    # Drop records with no superclass label
    has_label = df_labels.sum(axis=1) > 0
    df = df[has_label]
    
    print(f"      Records with at least one superclass label: {len(df):,}")
    print(f"      Dropped unlabeled records: {(~has_label).sum()}")
    
    return df


def verify_splits(df: pd.DataFrame) -> dict:
    """Verify the 10-fold stratified split."""
    print("[4/4] Verifying fold splits...")
    
    train_df = df[df.strat_fold.isin(TRAIN_FOLDS)]
    val_df   = df[df.strat_fold.isin(VAL_FOLD)]
    test_df  = df[df.strat_fold.isin(TEST_FOLD)]
    
    splits = {"train": train_df, "val": val_df, "test": test_df}
    
    print(f"\n  {'Split':<10} {'Records':>8}   Label distribution")
    print(f"  {'-'*60}")
    for split_name, split_df in splits.items():
        counts = split_df[CLASSES].sum().astype(int)
        count_str = "  ".join([f"{c}:{n}" for c, n in zip(CLASSES, counts)])
        print(f"  {split_name:<10} {len(split_df):>8}   {count_str}")
    
    return splits


def plot_class_distribution(df: pd.DataFrame, save_path: Path):
    """Plot label co-occurrence and class frequency."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Class frequency by split
    splits = {
        "Train": df[df.strat_fold.isin(TRAIN_FOLDS)],
        "Val":   df[df.strat_fold.isin(VAL_FOLD)],
        "Test":  df[df.strat_fold.isin(TEST_FOLD)],
    }
    
    freq_data = {}
    for split_name, split_df in splits.items():
        freq_data[split_name] = split_df[CLASSES].mean() * 100
    
    freq_df = pd.DataFrame(freq_data)
    freq_df.plot(kind="bar", ax=axes[0], rot=0, colormap="viridis")
    axes[0].set_title("Class Frequency by Split (%)", fontsize=13)
    axes[0].set_ylabel("Prevalence (%)")
    axes[0].set_xlabel("Diagnostic Superclass")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)
    
    # Co-occurrence heatmap
    cooccurrence = df[CLASSES].T.dot(df[CLASSES])
    # Normalize to conditional probabilities
    diag = np.diag(cooccurrence.values).astype(float)
    cooccurrence_norm = cooccurrence / diag[:, None]
    
    sns.heatmap(
        cooccurrence_norm, annot=True, fmt=".2f",
        cmap="Blues", ax=axes[1],
        xticklabels=CLASSES, yticklabels=CLASSES,
        vmin=0, vmax=1
    )
    axes[1].set_title("Label Co-occurrence (row-normalized)", fontsize=13)
    axes[1].set_xlabel("Target Class")
    axes[1].set_ylabel("Given Class")
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n  Class distribution plot saved → {save_path}")


def compute_normalization_stats(signals: np.ndarray, train_indices: np.ndarray) -> tuple:
    """Compute per-lead mean and std on training set for z-score normalization."""
    train_signals = signals[train_indices]  # (N_train, 12, 1000)
    mean = train_signals.mean(axis=(0, 2), keepdims=True)  # (1, 12, 1)
    std  = train_signals.std(axis=(0, 2), keepdims=True) + 1e-8
    return mean.squeeze(), std.squeeze()  # (12,), (12,)


# ─────────────────────────────────────────────────────────────────────────────
# PyTorch Dataset
# ─────────────────────────────────────────────────────────────────────────────
try:
    import torch
    from torch.utils.data import Dataset
    
    class PTBXLDataset(Dataset):
        """
        PyTorch Dataset for PTB-XL multi-label ECG classification.
        
        Args:
            signals   : np.ndarray of shape (N, 12, 1000)
            labels    : np.ndarray of shape (N, 5)  — binary multi-label
            mean      : np.ndarray of shape (12,)   — per-lead mean
            std       : np.ndarray of shape (12,)   — per-lead std
            augment   : bool — apply data augmentation
            aug_cfg   : dict — augmentation config from config.py
        """
        
        def __init__(self, signals, labels, mean, std, augment=False, aug_cfg=None):
            self.signals = signals.astype(np.float32)
            self.labels  = labels.astype(np.float32)
            self.mean    = mean.astype(np.float32)
            self.std     = std.astype(np.float32)
            self.augment = augment
            self.aug_cfg = aug_cfg or {}
        
        def __len__(self):
            return len(self.signals)
        
        def __getitem__(self, idx):
            x = self.signals[idx].copy()  # (12, 1000)
            y = self.labels[idx].copy()
            
            # Z-score normalization per lead
            x = (x - self.mean[:, None]) / self.std[:, None]
            
            # Data augmentation (training only)
            if self.augment:
                x = self._augment(x)
            
            return torch.tensor(x), torch.tensor(y)
        
        def _augment(self, x: np.ndarray) -> np.ndarray:
            """Apply random augmentations to ECG signal."""
            from config import AUGMENTATION
            cfg = {**AUGMENTATION, **self.aug_cfg}
            
            if np.random.random() > cfg["aug_probability"]:
                return x
            
            # 1. Gaussian noise
            if cfg["gaussian_noise_std"] > 0:
                x += np.random.normal(0, cfg["gaussian_noise_std"], x.shape).astype(np.float32)
            
            # 2. Amplitude scaling (simulate electrode contact variation)
            scale = np.random.uniform(*cfg["amplitude_scale_range"])
            x = x * scale
            
            # 3. Time shift (circular)
            shift = np.random.randint(-cfg["time_shift_max"], cfg["time_shift_max"] + 1)
            if shift != 0:
                x = np.roll(x, shift, axis=1)
            
            # 4. Random lead dropout (simulate poor electrode contact)
            if np.random.random() < cfg["lead_dropout_prob"]:
                drop_lead = np.random.randint(0, x.shape[0])
                x[drop_lead] = 0.0
            
            return x

except ImportError:
    print("  NOTE: PyTorch not installed — Dataset class not available.")
    PTBXLDataset = None


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  Heart Reader — Data Preprocessing")
    print("=" * 60)
    
    # Check data directory
    if not DATABASE_CSV.exists():
        print(f"\n❌ ERROR: {DATABASE_CSV} not found.")
        print("   Please run: bash scripts/01_download_data.sh")
        sys.exit(1)
    
    # Load data
    df, signals = load_raw_data(sampling_rate=SAMPLING_RATE)
    
    # Extract superclass labels
    df = aggregate_diagnostic_labels(df)
    
    # Verify split integrity
    splits = verify_splits(df)
    
    # Compute normalization statistics
    train_indices = df[df.strat_fold.isin(TRAIN_FOLDS)].index.values
    # Map ecg_id index to positional index for signals array
    all_ids = df.index.values
    train_pos_idx = np.where(np.isin(all_ids, train_indices))[0]
    
    mean, std = compute_normalization_stats(signals, train_pos_idx)
    print(f"\n  Normalization stats (per lead):")
    print(f"  Mean range: [{mean.min():.4f}, {mean.max():.4f}]")
    print(f"  Std  range: [{std.min():.4f}, {std.max():.4f}]")
    
    # Save processed metadata
    save_path = RESULTS_DIR / "ptbxl_labels.csv"
    df[CLASSES + ["strat_fold"]].to_csv(save_path)
    print(f"\n  Labels saved → {save_path}")
    
    # Save normalization stats
    np.save(RESULTS_DIR / "norm_mean.npy", mean)
    np.save(RESULTS_DIR / "norm_std.npy", std)
    print(f"  Normalization stats saved → {RESULTS_DIR}/norm_*.npy")
    
    # Plot class distribution
    plot_class_distribution(df, RESULTS_DIR / "class_distribution.png")
    
    print("\n✅ Preprocessing complete!")
    print("   Next step: python scripts/03_train.py")


if __name__ == "__main__":
    main()
