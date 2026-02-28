"""
03_train.py — Full training pipeline for Heart Reader Challenge

Features:
  - Mixed-precision training (AMP) for GPU efficiency
  - Cosine annealing LR schedule with linear warmup
  - Early stopping with model checkpointing
  - TensorBoard logging
  - Per-epoch validation with macro F1 and AUC
  - Gradient clipping

Run: python scripts/03_train.py [--model resnet1d_attention] [--epochs 80] [--debug]
"""

import sys
import os
import argparse
import time
import json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torch.cuda.amp import GradScaler, autocast
from sklearn.metrics import f1_score, roc_auc_score

from config import (
    DATA_DIR, RESULTS_DIR, CHECKPOINT_DIR, LOG_DIR, RESULTS_DIR,
    DATABASE_CSV, RECORDS_100HZ,
    CLASSES, NUM_CLASSES, TRAIN_FOLDS, VAL_FOLD, TEST_FOLD,
    SAMPLING_RATE, SIGNAL_LENGTH, NUM_LEADS,
    MODEL_TYPE, RESNET_CONFIG,
    BATCH_SIZE, NUM_EPOCHS, LEARNING_RATE, WEIGHT_DECAY,
    WARMUP_EPOCHS, PATIENCE, GRAD_CLIP,
    FOCAL_GAMMA, FOCAL_ALPHA,
    BEST_MODEL_PATH, FINAL_MODEL_PATH,
    SEED, NUM_WORKERS, PIN_MEMORY,
    CLASSIFICATION_THRESHOLD,
)

# Import model and dataset
sys.path.insert(0, str(RESULTS_DIR.parent))
from models.ecg_model import build_model, AsymmetricFocalLoss
from scripts.preprocess_utils import load_dataset   # Helper, defined below


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def set_seed(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        print("  Device: Apple Silicon MPS")
    else:
        device = torch.device("cpu")
        print("  Device: CPU (training will be slow — consider Google Colab)")
    return device


def build_loaders(signals, labels_df):
    """Create train/val/test DataLoaders."""
    from scripts.preprocess_utils import PTBXLDataset, load_norm_stats
    
    mean, std = load_norm_stats()
    
    def make_split(folds, augment):
        idx = labels_df[labels_df.strat_fold.isin(folds)].index.values
        # Map ecg_id to positional index
        all_ids = labels_df.index.values
        pos_idx = np.where(np.isin(all_ids, idx))[0]
        split_signals = signals[pos_idx]
        split_labels  = labels_df.loc[idx, CLASSES].values
        return PTBXLDataset(split_signals, split_labels, mean, std, augment=augment)
    
    train_ds = make_split(TRAIN_FOLDS, augment=True)
    val_ds   = make_split(VAL_FOLD,    augment=False)
    test_ds  = make_split(TEST_FOLD,   augment=False)
    
    print(f"  Train: {len(train_ds):,} | Val: {len(val_ds):,} | Test: {len(test_ds):,}")
    
    loader_kwargs = dict(
        batch_size=BATCH_SIZE, num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY, persistent_workers=(NUM_WORKERS > 0)
    )
    train_loader = DataLoader(train_ds, shuffle=True, **loader_kwargs)
    val_loader   = DataLoader(val_ds,   shuffle=False, **loader_kwargs)
    test_loader  = DataLoader(test_ds,  shuffle=False, **loader_kwargs)
    
    return train_loader, val_loader, test_loader


def compute_pos_weight(labels_df: pd.DataFrame) -> torch.Tensor:
    """
    Compute BCE pos_weight = (N_neg / N_pos) per class.
    Helps with class imbalance.
    """
    train_labels = labels_df[labels_df.strat_fold.isin(TRAIN_FOLDS)][CLASSES].values
    n_pos = train_labels.sum(axis=0)
    n_neg = len(train_labels) - n_pos
    pos_weight = torch.tensor(n_neg / (n_pos + 1e-8), dtype=torch.float32)
    print(f"  Pos weights: " + "  ".join([f"{c}:{w:.1f}" for c, w in zip(CLASSES, pos_weight)]))
    return pos_weight


def get_scheduler(optimizer, n_train_steps: int):
    """Cosine annealing with linear warmup."""
    from torch.optim.lr_scheduler import LambdaLR
    
    warmup_steps = WARMUP_EPOCHS * n_train_steps
    total_steps  = NUM_EPOCHS * n_train_steps
    
    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + np.cos(np.pi * progress))
    
    return LambdaLR(optimizer, lr_lambda)


# ─────────────────────────────────────────────────────────────────────────────
# Train / Eval
# ─────────────────────────────────────────────────────────────────────────────

def train_epoch(model, loader, optimizer, criterion, scaler, scheduler, device, grad_clip):
    model.train()
    total_loss = 0.0
    all_probs, all_targets = [], []
    
    for batch_idx, (x, y) in enumerate(loader):
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        
        with autocast(enabled=(device.type == "cuda")):
            logits = model(x)
            loss   = criterion(logits, y)
        
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        
        total_loss += loss.item()
        all_probs.append(torch.sigmoid(logits).detach().cpu().numpy())
        all_targets.append(y.cpu().numpy())
    
    probs   = np.concatenate(all_probs)
    targets = np.concatenate(all_targets)
    preds   = (probs >= CLASSIFICATION_THRESHOLD).astype(int)
    
    macro_f1  = f1_score(targets, preds, average="macro", zero_division=0)
    macro_auc = roc_auc_score(targets, probs, average="macro")
    
    return total_loss / len(loader), macro_f1, macro_auc


@torch.no_grad()
def eval_epoch(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_probs, all_targets = [], []
    
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        with autocast(enabled=(device.type == "cuda")):
            logits = model(x)
            loss   = criterion(logits, y)
        
        total_loss += loss.item()
        all_probs.append(torch.sigmoid(logits).cpu().numpy())
        all_targets.append(y.cpu().numpy())
    
    probs   = np.concatenate(all_probs)
    targets = np.concatenate(all_targets)
    preds   = (probs >= CLASSIFICATION_THRESHOLD).astype(int)
    
    macro_f1  = f1_score(targets, preds, average="macro", zero_division=0)
    macro_auc = roc_auc_score(targets, probs, average="macro")
    per_class_f1 = f1_score(targets, preds, average=None, zero_division=0)
    
    return total_loss / len(loader), macro_f1, macro_auc, per_class_f1, probs, targets


# ─────────────────────────────────────────────────────────────────────────────
# Main Training Loop
# ─────────────────────────────────────────────────────────────────────────────

def train(args):
    set_seed(SEED)
    device = get_device()
    
    print("\n[1/5] Loading data...")
    signals, labels_df = load_dataset()
    train_loader, val_loader, test_loader = build_loaders(signals, labels_df)
    
    print("\n[2/5] Building model...")
    model_kwargs = {**RESNET_CONFIG, "in_channels": NUM_LEADS, "num_classes": NUM_CLASSES}
    model = build_model(args.model, **model_kwargs).to(device)
    
    # Loss function
    pos_weight = compute_pos_weight(labels_df).to(device)
    criterion  = AsymmetricFocalLoss(gamma_neg=4.0)   # AFL handles imbalance well
    
    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    
    # Scheduler
    scheduler = get_scheduler(optimizer, len(train_loader))
    scaler    = GradScaler(enabled=(device.type == "cuda"))
    
    print(f"\n[3/5] Training for up to {NUM_EPOCHS} epochs (patience={PATIENCE})...")
    print(f"  LR={LEARNING_RATE} | Batch={BATCH_SIZE} | Device={device}")
    
    writer        = SummaryWriter(LOG_DIR)
    best_val_f1   = 0.0
    patience_cnt  = 0
    history       = []
    
    for epoch in range(1, NUM_EPOCHS + 1):
        t0 = time.time()
        
        train_loss, train_f1, train_auc = train_epoch(
            model, train_loader, optimizer, criterion, scaler, scheduler, device, GRAD_CLIP
        )
        val_loss, val_f1, val_auc, per_class_f1, _, _ = eval_epoch(
            model, val_loader, criterion, device
        )
        
        elapsed = time.time() - t0
        
        # Log
        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("Loss/val",   val_loss,   epoch)
        writer.add_scalar("F1/train",   train_f1,   epoch)
        writer.add_scalar("F1/val",     val_f1,     epoch)
        writer.add_scalar("AUC/val",    val_auc,    epoch)
        writer.add_scalar("LR", optimizer.param_groups[0]["lr"], epoch)
        
        per_class_str = "  ".join([f"{c}:{f1:.3f}" for c, f1 in zip(CLASSES, per_class_f1)])
        print(
            f"  Epoch {epoch:3d}/{NUM_EPOCHS} | "
            f"Loss {train_loss:.4f}/{val_loss:.4f} | "
            f"F1 {train_f1:.4f}/{val_f1:.4f} | "
            f"AUC {val_auc:.4f} | "
            f"{elapsed:.1f}s | "
            f"[{per_class_str}]"
        )
        
        history.append({
            "epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
            "train_f1": train_f1, "val_f1": val_f1, "val_auc": val_auc
        })
        
        # Checkpoint
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            patience_cnt = 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_f1": val_f1,
                "val_auc": val_auc,
                "config": model_kwargs,
            }, BEST_MODEL_PATH)
            print(f"  ✅ New best model saved (val_f1={val_f1:.4f})")
        else:
            patience_cnt += 1
            if patience_cnt >= PATIENCE:
                print(f"\n  Early stopping at epoch {epoch} (no improvement for {PATIENCE} epochs)")
                break
        
        if args.debug and epoch >= 3:
            print("  Debug mode: stopping after 3 epochs")
            break
    
    # Save final model and history
    torch.save(model.state_dict(), FINAL_MODEL_PATH)
    pd.DataFrame(history).to_csv(RESULTS_DIR / "training_history.csv", index=False)
    writer.close()
    
    print(f"\n[4/5] Loading best model for final evaluation...")
    ckpt = torch.load(BEST_MODEL_PATH, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    
    print(f"[5/5] Final evaluation on TEST set (fold 10)...")
    _, test_f1, test_auc, test_per_class_f1, test_probs, test_targets = eval_epoch(
        model, test_loader, criterion, device
    )
    
    print(f"\n{'='*60}")
    print(f"  FINAL TEST RESULTS")
    print(f"{'='*60}")
    print(f"  Macro F1-Score : {test_f1:.4f}")
    print(f"  Macro AUC      : {test_auc:.4f}")
    print(f"\n  Per-class F1:")
    for cls, f1 in zip(CLASSES, test_per_class_f1):
        print(f"    {cls:<6}: {f1:.4f}")
    
    # Save results
    results = {
        "test_macro_f1": test_f1,
        "test_macro_auc": test_auc,
        "per_class_f1": dict(zip(CLASSES, test_per_class_f1.tolist())),
        "best_val_f1": best_val_f1,
        "model_type": args.model,
    }
    with open(RESULTS_DIR / "test_results.json", "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"\n  Results saved → {RESULTS_DIR}/test_results.json")
    print("  Next step: python scripts/04_evaluate.py")
    
    return model, test_f1, test_auc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Heart Reader ECG classifier")
    parser.add_argument("--model",  type=str, default=MODEL_TYPE,
                        choices=["resnet1d_attention", "cnn_bilstm", "inception1d"])
    parser.add_argument("--epochs", type=int, default=None,
                        help="Override NUM_EPOCHS from config")
    parser.add_argument("--debug",  action="store_true",
                        help="Run 3 epochs only for debugging")
    args = parser.parse_args()
    
    if args.epochs:
        import config
        config.NUM_EPOCHS = args.epochs
    
    print("=" * 60)
    print("  Heart Reader — Training Pipeline")
    print("=" * 60)
    
    train(args)
