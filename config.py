"""
config.py — Central configuration for Heart Reader Challenge
All paths, hyperparameters, and constants in one place.
"""
import os
from pathlib import Path

# ─────────────────────────── Paths ───────────────────────────────────────────
ROOT_DIR        = Path(__file__).parent
DATA_DIR        = ROOT_DIR / "data" / "ptb-xl"
RESULTS_DIR     = ROOT_DIR / "results"
CHECKPOINT_DIR  = RESULTS_DIR / "checkpoints"
LOG_DIR         = RESULTS_DIR / "logs"

# PTB-XL specific
DATABASE_CSV    = DATA_DIR / "ptbxl_database.csv"
SCP_STATEMENTS  = DATA_DIR / "scp_statements.csv"
RECORDS_100HZ   = DATA_DIR / "records100"  # 100Hz downsampled signals

# Output artifacts
BEST_MODEL_PATH     = CHECKPOINT_DIR / "best_model.pt"
FINAL_MODEL_PATH    = CHECKPOINT_DIR / "final_model.pt"
ONNX_MODEL_PATH     = RESULTS_DIR / "heart_reader.onnx"
TFLITE_MODEL_PATH   = RESULTS_DIR / "heart_reader.tflite"
TFLITE_QUANT_PATH   = RESULTS_DIR / "heart_reader_int8.tflite"
REPORT_PATH         = RESULTS_DIR / "performance_report.txt"

# Create directories on import
for d in [DATA_DIR, RESULTS_DIR, CHECKPOINT_DIR, LOG_DIR]:
    os.makedirs(d, exist_ok=True)

# ──────────────────────── Data Configuration ─────────────────────────────────
# Five diagnostic superclasses (multi-label)
CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
NUM_CLASSES = len(CLASSES)

# PTB-XL recommended train/val/test split
TRAIN_FOLDS = [1, 2, 3, 4, 5, 6, 7, 8]
VAL_FOLD    = [9]
TEST_FOLD   = [10]

# Signal properties (100Hz × 10 seconds = 1000 samples, 12 leads)
SAMPLING_RATE = 100       # Hz
SIGNAL_LENGTH = 1000      # samples
NUM_LEADS     = 12

# ──────────────────────── Model Architecture ─────────────────────────────────
MODEL_TYPE = "resnet1d_attention"   # Options: resnet1d_attention, cnn_lstm, inception1d

# ResNet1D + Attention
RESNET_CONFIG = {
    "base_filters"    : 64,
    "kernel_size"     : 9,
    "n_blocks"        : 8,          # Residual blocks
    "dropout"         : 0.3,
    "n_attn_heads"    : 8,
    "attn_dropout"    : 0.1,
}

# ──────────────────────── Training Hyperparameters ───────────────────────────
BATCH_SIZE          = 64
NUM_EPOCHS          = 80
LEARNING_RATE       = 1e-3
WEIGHT_DECAY        = 1e-4
WARMUP_EPOCHS       = 5
PATIENCE            = 15            # Early stopping patience
GRAD_CLIP           = 1.0           # Gradient clipping

# Focal loss parameters (handles class imbalance in multi-label setting)
FOCAL_GAMMA         = 2.0
FOCAL_ALPHA         = 0.25

# ──────────────────────── Data Augmentation ──────────────────────────────────
AUGMENTATION = {
    "gaussian_noise_std"    : 0.01,
    "amplitude_scale_range" : (0.8, 1.2),
    "time_shift_max"        : 50,       # samples
    "lead_dropout_prob"     : 0.1,      # Randomly zero one lead
    "aug_probability"       : 0.7,      # Apply augmentation 70% of time
}

# ──────────────────────── Evaluation ─────────────────────────────────────────
CLASSIFICATION_THRESHOLD = 0.5      # Sigmoid threshold for binary prediction
METRICS = ["macro_f1", "macro_auc", "per_class_f1", "per_class_auc"]

# ──────────────────────── Edge Deployment ────────────────────────────────────
QUANTIZATION_CALIBRATION_SAMPLES = 200   # Samples for INT8 calibration
TARGET_DEVICE = "raspberry_pi_5"

# ──────────────────────── Reproducibility ────────────────────────────────────
SEED = 42
NUM_WORKERS = 4
PIN_MEMORY  = True
