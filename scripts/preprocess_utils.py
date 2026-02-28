"""
preprocess_utils.py — Shared dataset loading utilities

Imported by 03_train.py, 04_evaluate.py, and 05_export_tflite.py.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import ast
import numpy as np
import pandas as pd
import wfdb
import torch
from torch.utils.data import Dataset
from pathlib import Path

from config import (
    DATA_DIR, DATABASE_CSV, SCP_STATEMENTS, RESULTS_DIR,
    CLASSES, TRAIN_FOLDS, VAL_FOLD, TEST_FOLD,
    SAMPLING_RATE, SIGNAL_LENGTH, NUM_LEADS,
    AUGMENTATION,
)


def load_dataset(sampling_rate: int = SAMPLING_RATE):
    """
    Load PTB-XL signals and labels.
    Returns: (signals: np.ndarray shape (N, 12, 1000), labels_df: pd.DataFrame)
    """
    print(f"  Loading database from {DATABASE_CSV}")
    df = pd.read_csv(DATABASE_CSV, index_col="ecg_id")
    df.scp_codes = df.scp_codes.apply(ast.literal_eval)
    
    # Load SCP→superclass mapping
    scp_df = pd.read_csv(SCP_STATEMENTS, index_col=0)
    scp_diagnostic = scp_df[scp_df.diagnostic == 1]
    
    def get_superclass_labels(scp_codes):
        result = {cls: 0 for cls in CLASSES}
        for code, likelihood in scp_codes.items():
            if code in scp_diagnostic.index:
                sc = scp_diagnostic.loc[code, "diagnostic_class"]
                if sc in result:
                    result[sc] = max(result[sc], likelihood)
        return result
    
    label_cols = df.scp_codes.apply(get_superclass_labels).apply(pd.Series)
    binary_labels = (label_cols >= 50).astype(int)
    df = pd.concat([df, binary_labels], axis=1)
    df = df[binary_labels.sum(axis=1) > 0]  # Drop unlabeled
    
    print(f"  {len(df):,} labeled records")
    
    # Load waveforms
    print(f"  Loading {sampling_rate}Hz ECG waveforms...")
    signals = []
    for i, (_, row) in enumerate(df.iterrows()):
        fname = DATA_DIR / row.filename_lr
        try:
            sig, _ = wfdb.rdsamp(str(fname))
            signals.append(sig.T)  # (12, 1000)
        except Exception:
            signals.append(np.zeros((NUM_LEADS, SIGNAL_LENGTH), dtype=np.float32))
        if (i + 1) % 3000 == 0:
            print(f"    {i+1:,}/{len(df):,}")
    
    signals = np.array(signals, dtype=np.float32)
    print(f"  Signals loaded: {signals.shape}")
    return signals, df


def load_norm_stats():
    """Load pre-computed normalization stats (created by 02_preprocess.py)."""
    mean_path = RESULTS_DIR / "norm_mean.npy"
    std_path  = RESULTS_DIR / "norm_std.npy"
    
    if mean_path.exists() and std_path.exists():
        return np.load(mean_path), np.load(std_path)
    
    # Fallback: compute on the fly (approximate)
    print("  WARNING: Normalization stats not found. Run 02_preprocess.py first.")
    print("  Using default stats (mean=0, std=1).")
    return np.zeros(NUM_LEADS, dtype=np.float32), np.ones(NUM_LEADS, dtype=np.float32)


class PTBXLDataset(Dataset):
    """PyTorch Dataset for PTB-XL multi-label ECG classification."""
    
    def __init__(self, signals, labels, mean, std, augment=False):
        self.signals = signals.astype(np.float32)
        self.labels  = labels.astype(np.float32)
        self.mean    = mean.astype(np.float32)
        self.std     = std.astype(np.float32)
        self.augment = augment
    
    def __len__(self):
        return len(self.signals)
    
    def __getitem__(self, idx):
        x = self.signals[idx].copy()  # (12, 1000)
        y = self.labels[idx].copy()
        
        # Z-score normalize per lead
        x = (x - self.mean[:, None]) / self.std[:, None]
        
        if self.augment:
            x = self._augment(x)
        
        return torch.tensor(x), torch.tensor(y)
    
    def _augment(self, x):
        cfg = AUGMENTATION
        if np.random.random() > cfg["aug_probability"]:
            return x
        
        x += np.random.normal(0, cfg["gaussian_noise_std"], x.shape).astype(np.float32)
        scale = np.random.uniform(*cfg["amplitude_scale_range"])
        x *= scale
        
        shift = np.random.randint(-cfg["time_shift_max"], cfg["time_shift_max"] + 1)
        if shift != 0:
            x = np.roll(x, shift, axis=1)
        
        if np.random.random() < cfg["lead_dropout_prob"]:
            x[np.random.randint(0, x.shape[0])] = 0.0
        
        return x
