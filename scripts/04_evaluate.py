"""
04_evaluate.py — Comprehensive evaluation of trained Heart Reader model

Generates:
  - Macro / micro F1, AUC-ROC on test set
  - Per-class precision, recall, F1
  - ROC curves (one per class)
  - Precision-Recall curves
  - Multi-label confusion matrix
  - Threshold optimization analysis
  - Performance report (text)

Run: python scripts/04_evaluate.py [--model-path results/checkpoints/best_model.pt]
"""

import sys
import os
import argparse
import json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (
    f1_score, roc_auc_score, precision_score, recall_score,
    roc_curve, precision_recall_curve, average_precision_score,
    multilabel_confusion_matrix,
)

from config import (
    RESULTS_DIR, CHECKPOINT_DIR, BEST_MODEL_PATH,
    CLASSES, NUM_CLASSES, NUM_LEADS, TEST_FOLD,
    BATCH_SIZE, NUM_WORKERS, PIN_MEMORY,
    MODEL_TYPE, RESNET_CONFIG, SEED, REPORT_PATH,
    CLASSIFICATION_THRESHOLD,
)
from models.ecg_model import build_model
from scripts.preprocess_utils import load_dataset, PTBXLDataset, load_norm_stats


# ─────────────────────────────────────────────────────────────────────────────

def load_model_from_checkpoint(path, device):
    ckpt = torch.load(path, map_location=device)
    config = ckpt.get("config", {**RESNET_CONFIG, "in_channels": NUM_LEADS, "num_classes": NUM_CLASSES})
    model = build_model(MODEL_TYPE, **config).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"  Loaded model from {path}  (epoch {ckpt.get('epoch', '?')}, val_f1={ckpt.get('val_f1', '?'):.4f})")
    return model


@torch.no_grad()
def get_predictions(model, loader, device):
    """Run inference and collect probabilities + ground truth."""
    all_probs, all_targets = [], []
    for x, y in loader:
        x = x.to(device)
        probs = torch.sigmoid(model(x)).cpu().numpy()
        all_probs.append(probs)
        all_targets.append(y.numpy())
    return np.concatenate(all_probs), np.concatenate(all_targets)


def find_optimal_thresholds(probs, targets):
    """Find per-class threshold that maximizes F1 on validation set."""
    thresholds = {}
    for i, cls in enumerate(CLASSES):
        best_t, best_f1 = 0.5, 0.0
        for t in np.arange(0.1, 0.91, 0.05):
            preds = (probs[:, i] >= t).astype(int)
            f1 = f1_score(targets[:, i], preds, zero_division=0)
            if f1 > best_f1:
                best_f1, best_t = f1, t
        thresholds[cls] = best_t
    return thresholds


def compute_full_metrics(probs, targets, thresholds=None):
    """Compute comprehensive classification metrics."""
    if thresholds is None:
        thresholds = {cls: CLASSIFICATION_THRESHOLD for cls in CLASSES}
    
    preds = np.zeros_like(probs, dtype=int)
    for i, cls in enumerate(CLASSES):
        preds[:, i] = (probs[:, i] >= thresholds[cls]).astype(int)
    
    metrics = {
        "macro_f1"         : f1_score(targets, preds, average="macro",  zero_division=0),
        "micro_f1"         : f1_score(targets, preds, average="micro",  zero_division=0),
        "weighted_f1"      : f1_score(targets, preds, average="weighted", zero_division=0),
        "macro_auc"        : roc_auc_score(targets, probs, average="macro"),
        "micro_auc"        : roc_auc_score(targets, probs, average="micro"),
        "macro_precision"  : precision_score(targets, preds, average="macro", zero_division=0),
        "macro_recall"     : recall_score(targets, preds, average="macro", zero_division=0),
        "per_class": {}
    }
    
    per_class_f1  = f1_score(targets, preds, average=None, zero_division=0)
    per_class_prec = precision_score(targets, preds, average=None, zero_division=0)
    per_class_rec  = recall_score(targets, preds, average=None, zero_division=0)
    per_class_auc  = roc_auc_score(targets, probs, average=None)
    per_class_ap   = average_precision_score(targets, probs, average=None)
    
    for i, cls in enumerate(CLASSES):
        metrics["per_class"][cls] = {
            "f1"        : float(per_class_f1[i]),
            "precision" : float(per_class_prec[i]),
            "recall"    : float(per_class_rec[i]),
            "auc"       : float(per_class_auc[i]),
            "ap"        : float(per_class_ap[i]),
            "threshold" : thresholds[cls],
        }
    
    return metrics, preds


def plot_roc_curves(probs, targets, save_path):
    """Plot ROC curves for all 5 classes + macro average."""
    fig, ax = plt.subplots(figsize=(9, 7))
    
    colors = ["#e74c3c", "#3498db", "#2ecc71", "#f39c12", "#9b59b6"]
    
    for i, (cls, color) in enumerate(zip(CLASSES, colors)):
        fpr, tpr, _ = roc_curve(targets[:, i], probs[:, i])
        auc = roc_auc_score(targets[:, i], probs[:, i])
        ax.plot(fpr, tpr, color=color, lw=2, label=f"{cls} (AUC = {auc:.3f})")
    
    # Macro-average
    macro_auc = roc_auc_score(targets, probs, average="macro")
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title(f"ROC Curves — Macro AUC = {macro_auc:.4f}", fontsize=13)
    ax.legend(loc="lower right", fontsize=11)
    ax.grid(alpha=0.3)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ROC curves saved → {save_path}")


def plot_pr_curves(probs, targets, save_path):
    """Plot Precision-Recall curves."""
    fig, ax = plt.subplots(figsize=(9, 7))
    colors = ["#e74c3c", "#3498db", "#2ecc71", "#f39c12", "#9b59b6"]
    
    for i, (cls, color) in enumerate(zip(CLASSES, colors)):
        prec, rec, _ = precision_recall_curve(targets[:, i], probs[:, i])
        ap = average_precision_score(targets[:, i], probs[:, i])
        ax.plot(rec, prec, color=color, lw=2, label=f"{cls} (AP = {ap:.3f})")
    
    macro_ap = average_precision_score(targets, probs, average="macro")
    ax.set_xlabel("Recall", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title(f"Precision-Recall Curves — Macro AP = {macro_ap:.4f}", fontsize=13)
    ax.legend(loc="lower left", fontsize=11)
    ax.grid(alpha=0.3)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  PR curves saved → {save_path}")


def plot_confusion_matrices(probs, targets, save_path):
    """Per-class binary confusion matrices."""
    preds = (probs >= CLASSIFICATION_THRESHOLD).astype(int)
    cms = multilabel_confusion_matrix(targets, preds)
    
    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    
    for i, (cls, cm, ax) in enumerate(zip(CLASSES, cms, axes)):
        # cm shape: (2, 2) where rows=actual, cols=predicted
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
        sns.heatmap(
            cm_norm, annot=True, fmt=".2f", cmap="Blues",
            ax=ax, vmin=0, vmax=1,
            xticklabels=["Neg", "Pos"],
            yticklabels=["Neg", "Pos"],
        )
        ax.set_title(f"{cls}", fontsize=12)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual" if i == 0 else "")
    
    plt.suptitle("Per-class Confusion Matrices (normalized)", fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Confusion matrices saved → {save_path}")


def plot_threshold_analysis(probs, targets, save_path):
    """Show F1 vs threshold for each class."""
    thresholds_range = np.arange(0.05, 0.95, 0.025)
    colors = ["#e74c3c", "#3498db", "#2ecc71", "#f39c12", "#9b59b6"]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    for i, (cls, color) in enumerate(zip(CLASSES, colors)):
        f1s = []
        for t in thresholds_range:
            preds = (probs[:, i] >= t).astype(int)
            f1s.append(f1_score(targets[:, i], preds, zero_division=0))
        ax.plot(thresholds_range, f1s, color=color, lw=2, label=cls)
        opt_idx = np.argmax(f1s)
        ax.axvline(thresholds_range[opt_idx], color=color, lw=0.8, linestyle="--", alpha=0.5)
    
    ax.axvline(CLASSIFICATION_THRESHOLD, color="black", lw=1.5, linestyle=":", label=f"Default ({CLASSIFICATION_THRESHOLD})")
    ax.set_xlabel("Classification Threshold", fontsize=12)
    ax.set_ylabel("F1 Score", fontsize=12)
    ax.set_title("F1 Score vs Classification Threshold", fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(alpha=0.3)
    ax.set_xlim([0.05, 0.95])
    ax.set_ylim([0, 1.02])
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Threshold analysis saved → {save_path}")


def write_report(metrics, thresholds, model_path, report_path):
    """Write human-readable performance report."""
    lines = [
        "=" * 60,
        "  HEART READER — PERFORMANCE REPORT",
        "  PTB-XL Multi-Label ECG Classification",
        "=" * 60,
        "",
        f"  Model:    {model_path}",
        f"  Test set: Fold 10 (PTB-XL recommended split)",
        "",
        "  AGGREGATE METRICS",
        "  " + "-" * 40,
        f"  Macro F1-Score  : {metrics['macro_f1']:.4f}",
        f"  Micro F1-Score  : {metrics['micro_f1']:.4f}",
        f"  Weighted F1     : {metrics['weighted_f1']:.4f}",
        f"  Macro AUC-ROC   : {metrics['macro_auc']:.4f}",
        f"  Micro AUC-ROC   : {metrics['micro_auc']:.4f}",
        f"  Macro Precision : {metrics['macro_precision']:.4f}",
        f"  Macro Recall    : {metrics['macro_recall']:.4f}",
        "",
        "  PER-CLASS METRICS",
        "  " + "-" * 40,
        f"  {'Class':<8} {'F1':>6} {'Prec':>6} {'Rec':>6} {'AUC':>6} {'AP':>6} {'Thresh':>7}",
        "  " + "-" * 52,
    ]
    
    for cls, m in metrics["per_class"].items():
        lines.append(
            f"  {cls:<8} {m['f1']:>6.4f} {m['precision']:>6.4f} {m['recall']:>6.4f} "
            f"{m['auc']:>6.4f} {m['ap']:>6.4f} {m['threshold']:>7.2f}"
        )
    
    lines += [
        "",
        "  NOTES",
        "  " + "-" * 40,
        "  - Evaluation uses PTB-XL stratified fold 10 as test set.",
        "  - Multi-label: each ECG may belong to multiple superclasses.",
        "  - Thresholds optimized on validation set (fold 9).",
        "",
        "=" * 60,
    ]
    
    report_text = "\n".join(lines)
    print("\n" + report_text)
    
    with open(report_path, "w") as f:
        f.write(report_text)
    print(f"\n  Report saved → {report_path}")


# ─────────────────────────────────────────────────────────────────────────────

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print("=" * 60)
    print("  Heart Reader — Model Evaluation")
    print("=" * 60)
    
    # Load model
    print("\n[1/4] Loading model...")
    model = load_model_from_checkpoint(args.model_path, device)
    
    # Load data
    print("\n[2/4] Loading test data...")
    signals, labels_df = load_dataset()
    mean, std = load_norm_stats()
    
    test_idx = labels_df[labels_df.strat_fold.isin(TEST_FOLD)].index.values
    val_idx  = labels_df[labels_df.strat_fold.isin([9])].index.values
    all_ids  = labels_df.index.values
    
    def make_loader(idx):
        pos_idx = np.where(np.isin(all_ids, idx))[0]
        ds = PTBXLDataset(signals[pos_idx], labels_df.loc[idx, CLASSES].values, mean, std, augment=False)
        return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False,
                          num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)
    
    val_loader  = make_loader(val_idx)
    test_loader = make_loader(test_idx)
    
    # Optimize thresholds on validation set
    print("\n[3/4] Optimizing classification thresholds on validation set...")
    val_probs, val_targets = get_predictions(model, val_loader, device)
    thresholds = find_optimal_thresholds(val_probs, val_targets)
    print("  Optimal thresholds: " + "  ".join([f"{k}:{v:.2f}" for k, v in thresholds.items()]))
    
    # Evaluate on test set
    print("\n[4/4] Running test set evaluation...")
    test_probs, test_targets = get_predictions(model, test_loader, device)
    metrics, preds = compute_full_metrics(test_probs, test_targets, thresholds)
    
    # Plots
    print("\n  Generating evaluation plots...")
    plot_roc_curves(test_probs, test_targets, RESULTS_DIR / "roc_curves.png")
    plot_pr_curves(test_probs, test_targets, RESULTS_DIR / "pr_curves.png")
    plot_confusion_matrices(test_probs, test_targets, RESULTS_DIR / "confusion_matrices.png")
    plot_threshold_analysis(val_probs, val_targets, RESULTS_DIR / "threshold_analysis.png")
    
    # Training history plot (if available)
    history_path = RESULTS_DIR / "training_history.csv"
    if history_path.exists():
        plot_training_history(pd.read_csv(history_path), RESULTS_DIR / "training_history.png")
    
    # Report
    write_report(metrics, thresholds, args.model_path, REPORT_PATH)
    
    # Save full metrics JSON
    with open(RESULTS_DIR / "full_metrics.json", "w") as f:
        json.dump({**metrics, "thresholds": thresholds}, f, indent=2)
    
    print("\n✅ Evaluation complete!")
    print(f"   Macro F1: {metrics['macro_f1']:.4f}  |  Macro AUC: {metrics['macro_auc']:.4f}")
    print("   Next step: python scripts/05_export_tflite.py")


def plot_training_history(history_df, save_path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    
    ax1.plot(history_df.epoch, history_df.train_loss, label="Train", lw=2)
    ax1.plot(history_df.epoch, history_df.val_loss,   label="Val",   lw=2)
    ax1.set_title("Training Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(alpha=0.3)
    
    ax2.plot(history_df.epoch, history_df.train_f1, label="Train F1", lw=2)
    ax2.plot(history_df.epoch, history_df.val_f1,   label="Val F1",   lw=2)
    ax2.plot(history_df.epoch, history_df.val_auc,  label="Val AUC",  lw=2, linestyle="--")
    ax2.set_title("F1 & AUC")
    ax2.set_xlabel("Epoch")
    ax2.legend()
    ax2.grid(alpha=0.3)
    ax2.set_ylim([0, 1])
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Training history saved → {save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default=str(BEST_MODEL_PATH))
    args = parser.parse_args()
    main(args)
