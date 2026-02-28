# Heart Reader: Deep Learning ECG Diagnosis System

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Automated multi-label ECG diagnosis using deep learning on the PTB-XL dataset, targeting 5 diagnostic superclasses with optional edge deployment via TFLite.

## 🏆 Challenge Targets
- **NORM** – Normal sinus rhythm  
- **MI** – Myocardial Infarction  
- **STTC** – ST/T Change  
- **CD** – Conduction Disturbance  
- **HYP** – Hypertrophy  

## 📁 Project Structure

```
heart_reader/
├── README.md
├── requirements.txt
├── config.py                  # All hyperparameters & paths
├── scripts/
│   ├── 01_download_data.sh    # Download PTB-XL from PhysioNet
│   ├── 02_preprocess.py       # Data loading & preprocessing
│   ├── 03_train.py            # Model training
│   ├── 04_evaluate.py         # Evaluation (F1, AUC, confusion matrix)
│   └── 05_export_tflite.py    # Edge optimization & TFLite export
├── models/
│   └── ecg_model.py           # Model architectures (CNN-LSTM, ResNet1D, Transformer)
├── data/                      # PTB-XL data goes here
└── results/                   # Saved weights, plots, reports
```

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Download PTB-XL data
```bash
bash scripts/01_download_data.sh
```

### 3. Preprocess & verify splits
```bash
python scripts/02_preprocess.py
```

### 4. Train the model
```bash
python scripts/03_train.py
```

### 5. Evaluate on test set
```bash
python scripts/04_evaluate.py
```

### 6. Export to TFLite (optional)
```bash
python scripts/05_export_tflite.py
```

## 🧠 Model Architecture

The primary model is a **ResNet1D + Multi-head Self-Attention** hybrid:

1. **Input**: 12-lead ECG, 1000 samples @ 100Hz (10 seconds)
2. **Feature extraction**: Stack of 1D residual blocks with increasing dilation
3. **Temporal attention**: Multi-head self-attention across time steps
4. **Classification head**: Sigmoid output for 5 binary labels (multi-label)

Key design choices:
- Residual connections prevent vanishing gradients in deep networks
- Dilated convolutions capture both local morphology and long-range patterns
- Batch normalization + dropout for regularization
- Focal loss to handle class imbalance

## 📊 Expected Performance

| Metric | Expected |
|--------|----------|
| Macro F1-Score | ~0.85 |
| Macro AUC | ~0.93 |
| Model size | ~2.5MB |
| TFLite size (quantized) | ~0.7MB |
| Inference @ 100Hz (RPi 5) | ~120ms |

## 🔧 Edge Deployment (Raspberry Pi 5)

```bash
# On Raspberry Pi 5:
pip install tflite-runtime
python scripts/05_export_tflite.py --benchmark
```

Optimization pipeline:
1. PyTorch → ONNX
2. ONNX → TensorFlow (via onnx-tf)
3. TensorFlow → TFLite with INT8 quantization

## 📈 Training Details

- **Optimizer**: AdamW with cosine annealing
- **Loss**: Asymmetric Focal Loss (handles multi-label imbalance)
- **Data augmentation**: Gaussian noise, amplitude scaling, time warping
- **Batch size**: 64
- **Epochs**: 80 (early stopping with patience=15)

## 📋 Citation

```bibtex
@dataset{ptbxl2020,
  title={PTB-XL, a large publicly available electrocardiography dataset},
  author={Wagner, Patrick and Strodthoff, Nils and Bousseljot, Ralf-Dieter},
  year={2020},
  publisher={PhysioNet}
}
```
