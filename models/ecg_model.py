"""
models/ecg_model.py — ECG Classification Model Architectures

Implements three architectures:
  1. ResNet1D + Multi-Head Attention  (PRIMARY — best performance)
  2. CNN-BiLSTM                        (alternative)
  3. Inception1D                       (alternative)

Primary architecture design rationale:
  - 1D Residual blocks with dilated convolutions capture local QRS morphology
    (small kernels) and global rhythm patterns (dilated, large receptive field)
  - Multi-head self-attention learns inter-lead and temporal dependencies
  - BatchNorm + Dropout for robust regularization
  - Sigmoid output for independent multi-label classification
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# ─────────────────────────────────────────────────────────────────────────────
# Building Blocks
# ─────────────────────────────────────────────────────────────────────────────

class ResidualBlock1D(nn.Module):
    """
    1D Residual block with optional dilation.
    Architecture: Conv → BN → GELU → Dropout → Conv → BN → (+skip) → GELU
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 9,
        dilation: int = 1,
        dropout: float = 0.2,
        stride: int = 1,
    ):
        super().__init__()
        padding = (kernel_size - 1) * dilation // 2
        
        self.conv1 = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            padding=padding, dilation=dilation, stride=stride, bias=False
        )
        self.bn1   = nn.BatchNorm1d(out_channels)
        self.drop  = nn.Dropout(dropout)
        
        self.conv2 = nn.Conv1d(
            out_channels, out_channels, kernel_size,
            padding=padding, dilation=dilation, bias=False
        )
        self.bn2   = nn.BatchNorm1d(out_channels)
        
        # Skip connection: project if dimensions change
        self.skip = None
        if in_channels != out_channels or stride != 1:
            self.skip = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels),
            )
        
        self.act = nn.GELU()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.act(out)
        out = self.drop(out)
        out = self.conv2(out)
        out = self.bn2(out)
        
        if self.skip is not None:
            residual = self.skip(x)
        
        return self.act(out + residual)


class SEBlock1D(nn.Module):
    """Squeeze-and-Excitation block for channel attention."""
    
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, max(channels // reduction, 8)),
            nn.GELU(),
            nn.Linear(max(channels // reduction, 8), channels),
            nn.Sigmoid(),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.pool(x).squeeze(-1)
        w = self.fc(w).unsqueeze(-1)
        return x * w


class MultiHeadTemporalAttention(nn.Module):
    """
    Multi-head self-attention over temporal dimension.
    Input shape: (B, C, T)  →  Output: (B, C, T)
    """
    
    def __init__(self, embed_dim: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim  = embed_dim // num_heads
        self.scale     = math.sqrt(self.head_dim)
        
        self.qkv  = nn.Linear(embed_dim, embed_dim * 3, bias=False)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(embed_dim)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, T = x.shape
        
        # Transpose to (B, T, C) for attention
        x_t = x.permute(0, 2, 1)
        residual = x_t
        
        # QKV projection
        qkv = self.qkv(x_t)  # (B, T, 3*C)
        q, k, v = qkv.chunk(3, dim=-1)  # Each: (B, T, C)
        
        # Reshape to (B, heads, T, head_dim)
        def reshape(t):
            return t.view(B, T, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        
        q, k, v = reshape(q), reshape(k), reshape(v)
        
        # Scaled dot-product attention
        attn = (q @ k.transpose(-2, -1)) / self.scale  # (B, heads, T, T)
        attn = F.softmax(attn, dim=-1)
        attn = self.drop(attn)
        
        out = (attn @ v)  # (B, heads, T, head_dim)
        out = out.permute(0, 2, 1, 3).contiguous().view(B, T, C)
        out = self.proj(out)
        
        # Residual + LayerNorm
        out = self.norm(out + residual)
        
        return out.permute(0, 2, 1)  # Back to (B, C, T)


# ─────────────────────────────────────────────────────────────────────────────
# Primary Architecture: ResNet1D + Attention
# ─────────────────────────────────────────────────────────────────────────────

class ResNet1DAttention(nn.Module):
    """
    ResNet1D with Multi-Head Attention for ECG classification.
    
    Architecture:
      Input (B, 12, 1000)
        → Stem Conv
        → 4 Stages of Residual Blocks (progressively more filters + downsampling)
        → SE attention (channel-wise)
        → Multi-Head Temporal Attention
        → Global Average Pooling
        → Classification Head
      Output (B, 5)  — sigmoid for multi-label
    
    Receptive field covers ~10 seconds of ECG at 100Hz.
    """
    
    def __init__(
        self,
        in_channels: int = 12,
        num_classes: int = 5,
        base_filters: int = 64,
        kernel_size: int = 9,
        n_blocks: int = 8,
        dropout: float = 0.3,
        n_attn_heads: int = 8,
        attn_dropout: float = 0.1,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        
        # ── Stem ─────────────────────────────────────────────────────────────
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, base_filters, kernel_size=15, padding=7, bias=False),
            nn.BatchNorm1d(base_filters),
            nn.GELU(),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),  # 1000 → 500
        )
        
        # ── Residual Stages ───────────────────────────────────────────────────
        # Stage config: (out_filters, n_blocks, stride, dilation)
        stages_cfg = [
            (base_filters,      2, 1, 1),   # 500 → 500
            (base_filters * 2,  2, 2, 1),   # 500 → 250
            (base_filters * 4,  2, 2, 2),   # 250 → 125 (dilated)
            (base_filters * 8,  2, 2, 4),   # 125 → 63  (dilated)
        ]
        
        layers = []
        in_f = base_filters
        for out_f, n_b, stride, dilation in stages_cfg:
            # First block handles stride/channel change
            layers.append(ResidualBlock1D(
                in_f, out_f, kernel_size, dilation=dilation,
                dropout=dropout, stride=stride
            ))
            # Remaining blocks
            for _ in range(n_b - 1):
                layers.append(ResidualBlock1D(
                    out_f, out_f, kernel_size, dilation=dilation, dropout=dropout
                ))
            layers.append(SEBlock1D(out_f))
            in_f = out_f
        
        self.backbone = nn.Sequential(*layers)
        final_filters = base_filters * 8
        
        # ── Temporal Attention ────────────────────────────────────────────────
        self.attention = MultiHeadTemporalAttention(
            embed_dim=final_filters,
            num_heads=n_attn_heads,
            dropout=attn_dropout,
        )
        
        # ── Classifier ────────────────────────────────────────────────────────
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(final_filters, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )
        
        # Weight initialization
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        Args:
            x: (B, 12, 1000) — 12-lead ECG, 10 seconds at 100Hz
        Returns:
            logits: (B, 5) — raw logits (apply sigmoid for probabilities)
        """
        x = self.stem(x)          # (B, 64, 500)
        x = self.backbone(x)      # (B, 512, 63)
        x = self.attention(x)     # (B, 512, 63)
        x = self.pool(x)          # (B, 512, 1)
        x = self.classifier(x)    # (B, 5)
        return x
    
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Return class probabilities (sigmoid applied)."""
        return torch.sigmoid(self.forward(x))
    
    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ─────────────────────────────────────────────────────────────────────────────
# Alternative Architecture: CNN-BiLSTM
# ─────────────────────────────────────────────────────────────────────────────

class CNNBiLSTM(nn.Module):
    """
    CNN feature extractor followed by Bidirectional LSTM.
    Good for capturing sequential/rhythmic patterns.
    Slightly slower than pure CNN but captures temporal dynamics well.
    """
    
    def __init__(
        self,
        in_channels: int = 12,
        num_classes: int = 5,
        cnn_filters: list = None,
        lstm_hidden: int = 256,
        lstm_layers: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()
        if cnn_filters is None:
            cnn_filters = [32, 64, 128, 256]
        
        # CNN layers
        cnn_layers = []
        in_f = in_channels
        for out_f in cnn_filters:
            cnn_layers.extend([
                nn.Conv1d(in_f, out_f, kernel_size=7, padding=3, bias=False),
                nn.BatchNorm1d(out_f),
                nn.GELU(),
                nn.MaxPool1d(2),
                nn.Dropout(dropout / 2),
            ])
            in_f = out_f
        self.cnn = nn.Sequential(*cnn_layers)
        
        # BiLSTM
        self.lstm = nn.LSTM(
            input_size=cnn_filters[-1],
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0,
        )
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(lstm_hidden * 2, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.cnn(x)                          # (B, 256, T')
        x = x.permute(0, 2, 1)                   # (B, T', 256)
        out, _ = self.lstm(x)                    # (B, T', 512)
        x = out[:, -1, :]                        # Last timestep
        return self.classifier(x)                 # (B, 5)


# ─────────────────────────────────────────────────────────────────────────────
# Alternative Architecture: Inception1D
# ─────────────────────────────────────────────────────────────────────────────

class InceptionBlock1D(nn.Module):
    """Multi-scale Inception block for 1D signals."""
    
    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.2):
        super().__init__()
        branch_out = out_channels // 4
        
        self.branch1 = nn.Sequential(
            nn.Conv1d(in_channels, branch_out, 1, bias=False),
            nn.BatchNorm1d(branch_out), nn.GELU()
        )
        self.branch2 = nn.Sequential(
            nn.Conv1d(in_channels, branch_out, 1, bias=False), nn.GELU(),
            nn.Conv1d(branch_out, branch_out, 9, padding=4, bias=False),
            nn.BatchNorm1d(branch_out), nn.GELU()
        )
        self.branch3 = nn.Sequential(
            nn.Conv1d(in_channels, branch_out, 1, bias=False), nn.GELU(),
            nn.Conv1d(branch_out, branch_out, 19, padding=9, bias=False),
            nn.BatchNorm1d(branch_out), nn.GELU()
        )
        self.branch4 = nn.Sequential(
            nn.AvgPool1d(3, stride=1, padding=1),
            nn.Conv1d(in_channels, branch_out, 1, bias=False),
            nn.BatchNorm1d(branch_out), nn.GELU()
        )
        self.drop = nn.Dropout(dropout)
        
        self.skip = None
        if in_channels != out_channels:
            self.skip = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, 1, bias=False),
                nn.BatchNorm1d(out_channels)
            )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        branches = [self.branch1(x), self.branch2(x), self.branch3(x), self.branch4(x)]
        out = torch.cat(branches, dim=1)
        out = self.drop(out)
        if self.skip:
            x = self.skip(x)
        return F.gelu(out + x)


class Inception1D(nn.Module):
    """InceptionTime-inspired 1D network for ECG classification."""
    
    def __init__(self, in_channels=12, num_classes=5, n_blocks=6, filters=128, dropout=0.3):
        super().__init__()
        layers = [InceptionBlock1D(in_channels, filters, dropout)]
        for _ in range(n_blocks - 1):
            layers.append(InceptionBlock1D(filters, filters, dropout))
            layers.append(nn.MaxPool1d(2))
        self.net = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(filters, 128), nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x):
        return self.head(self.pool(self.net(x)))


# ─────────────────────────────────────────────────────────────────────────────
# Loss Functions
# ─────────────────────────────────────────────────────────────────────────────

class AsymmetricFocalLoss(nn.Module):
    """
    Asymmetric Focal Loss for multi-label classification.
    Addresses class imbalance by down-weighting easy negatives more than easy positives.
    
    Reference: Ben-Baruch et al., "Asymmetric Loss for Multi-Label Classification" (2021)
    """
    
    def __init__(
        self,
        gamma_pos: float = 0.0,   # Focusing for positives (0 = no focusing)
        gamma_neg: float = 4.0,   # Stronger focusing for negatives
        clip: float = 0.05,       # Probability margin to clip negatives
        eps: float = 1e-8,
    ):
        super().__init__()
        self.gamma_pos = gamma_pos
        self.gamma_neg = gamma_neg
        self.clip = clip
        self.eps = eps
    
    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        
        # Clip and shift negative probabilities
        if self.clip is not None:
            probs_neg = (probs + self.clip).clamp(max=1)
        else:
            probs_neg = probs
        
        # Log probabilities
        log_pos = torch.log(probs.clamp(min=self.eps))
        log_neg = torch.log((1 - probs_neg).clamp(min=self.eps))
        
        # Focusing weights
        w_pos = (1 - probs) ** self.gamma_pos
        w_neg = probs ** self.gamma_neg
        
        # Asymmetric focal loss
        loss = targets * w_pos * log_pos + (1 - targets) * w_neg * log_neg
        return -loss.mean()


class WeightedBCELoss(nn.Module):
    """Weighted BCE loss using inverse class frequency weights."""
    
    def __init__(self, pos_weight: torch.Tensor):
        super().__init__()
        self.criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    
    def forward(self, logits, targets):
        return self.criterion(logits, targets)


# ─────────────────────────────────────────────────────────────────────────────
# Factory function
# ─────────────────────────────────────────────────────────────────────────────

def build_model(model_type: str = "resnet1d_attention", **kwargs) -> nn.Module:
    """Instantiate a model by name."""
    architectures = {
        "resnet1d_attention": ResNet1DAttention,
        "cnn_bilstm":         CNNBiLSTM,
        "inception1d":        Inception1D,
    }
    if model_type not in architectures:
        raise ValueError(f"Unknown model type: {model_type}. Choose from {list(architectures)}")
    
    model = architectures[model_type](**kwargs)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Built {model_type} — {n_params:,} trainable parameters ({n_params/1e6:.2f}M)")
    return model


if __name__ == "__main__":
    # Quick sanity check
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    print("Model architecture test")
    print("-" * 40)
    
    for name in ["resnet1d_attention", "cnn_bilstm", "inception1d"]:
        model = build_model(name).to(device)
        x = torch.randn(4, 12, 1000).to(device)
        out = model(x)
        n = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"  {name:<25}  output: {out.shape}  params: {n:,}")
    
    # Test loss functions
    print("\nLoss function test")
    logits  = torch.randn(8, 5)
    targets = torch.randint(0, 2, (8, 5)).float()
    
    afl_loss = AsymmetricFocalLoss()(logits, targets)
    bce_loss = nn.BCEWithLogitsLoss()(logits, targets)
    print(f"  AFL loss: {afl_loss.item():.4f}  |  BCE loss: {bce_loss.item():.4f}")
    print("\n✅ All architecture tests passed!")
