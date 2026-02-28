"""
models/rpi_inference.py — Lightweight inference module for Raspberry Pi 5

Usage:
    from models.rpi_inference import HeartReaderInference
    
    reader = HeartReaderInference("heart_reader_int8.tflite")
    ecg_signal = ...  # numpy array (12, 1000) or (1000, 12)
    prediction = reader.predict(ecg_signal)
    print(prediction)
    # {'NORM': 0.12, 'MI': 0.87, 'STTC': 0.34, 'CD': 0.05, 'HYP': 0.11}

Compatible with both tflite-runtime (lightweight) and full TensorFlow.
Designed for real-time inference on Raspberry Pi 5 at ~100Hz ECG streams.
"""

import numpy as np
import time
from pathlib import Path


CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
NUM_LEADS = 12
SIGNAL_LENGTH = 1000


class HeartReaderInference:
    """
    Lightweight ECG inference engine for edge deployment.
    Uses TFLite for efficient CPU inference on Raspberry Pi 5.
    """
    
    def __init__(
        self,
        model_path: str,
        norm_mean: np.ndarray = None,
        norm_std: np.ndarray = None,
        threshold: float = 0.5,
    ):
        """
        Args:
            model_path  : Path to .tflite model file
            norm_mean   : Per-lead mean for normalization (shape: 12,)
                          If None, uses zero mean (not recommended for production)
            norm_std    : Per-lead std for normalization (shape: 12,)
                          If None, uses unit std
            threshold   : Classification threshold (default 0.5)
        """
        self.model_path = Path(model_path)
        self.threshold  = threshold
        
        # Load normalization stats
        self.norm_mean = norm_mean if norm_mean is not None else np.zeros(NUM_LEADS, dtype=np.float32)
        self.norm_std  = norm_std  if norm_std  is not None else np.ones(NUM_LEADS,  dtype=np.float32)
        
        # Load interpreter
        self.interpreter = self._load_interpreter()
        self.input_details  = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        self.is_quantized   = self.input_details[0]["dtype"] == np.int8
        
        print(f"HeartReader loaded: {self.model_path.name}")
        print(f"  Quantized: {self.is_quantized}")
        print(f"  Input shape: {self.input_details[0]['shape']}")
        
        if self.is_quantized:
            self.input_scale, self.input_zero_point = self.input_details[0]["quantization"]
            self.output_scale, self.output_zero_point = self.output_details[0]["quantization"]
    
    def _load_interpreter(self):
        """Load TFLite interpreter (tries tflite-runtime first, falls back to TF)."""
        try:
            import tflite_runtime.interpreter as tflite
            interpreter = tflite.Interpreter(model_path=str(self.model_path))
            interpreter.allocate_tensors()
            return interpreter
        except ImportError:
            pass
        
        try:
            import tensorflow.lite as tflite
            interpreter = tflite.Interpreter(model_path=str(self.model_path))
            interpreter.allocate_tensors()
            return interpreter
        except ImportError:
            raise ImportError(
                "Neither tflite-runtime nor tensorflow is installed.\n"
                "On Raspberry Pi: pip install tflite-runtime\n"
                "On other platforms: pip install tensorflow"
            )
    
    def preprocess(self, ecg: np.ndarray) -> np.ndarray:
        """
        Preprocess ECG signal for inference.
        
        Args:
            ecg: ECG signal with shape (12, 1000) or (1000, 12)
        Returns:
            Preprocessed signal with shape (1, 12, 1000) ready for inference
        """
        ecg = ecg.astype(np.float32)
        
        # Handle transposed input
        if ecg.shape == (SIGNAL_LENGTH, NUM_LEADS):
            ecg = ecg.T  # → (12, 1000)
        
        if ecg.shape != (NUM_LEADS, SIGNAL_LENGTH):
            raise ValueError(
                f"Unexpected ECG shape: {ecg.shape}. "
                f"Expected ({NUM_LEADS}, {SIGNAL_LENGTH}) or ({SIGNAL_LENGTH}, {NUM_LEADS})"
            )
        
        # Z-score normalization per lead
        ecg = (ecg - self.norm_mean[:, None]) / self.norm_std[:, None]
        
        # Add batch dimension
        return ecg[None, :, :]  # (1, 12, 1000)
    
    def predict_raw(self, ecg: np.ndarray) -> np.ndarray:
        """
        Run inference and return raw probabilities.
        
        Args:
            ecg: ECG signal (12, 1000) or (1000, 12)
        Returns:
            probabilities: np.ndarray of shape (5,) — one per class
        """
        x = self.preprocess(ecg)
        
        if self.is_quantized:
            x_int8 = np.round(x / self.input_scale + self.input_zero_point).astype(np.int8)
            self.interpreter.set_tensor(self.input_details[0]["index"], x_int8)
            self.interpreter.invoke()
            logits_int8 = self.interpreter.get_tensor(self.output_details[0]["index"])
            logits = (logits_int8.astype(np.float32) - self.output_zero_point) * self.output_scale
        else:
            self.interpreter.set_tensor(self.input_details[0]["index"], x)
            self.interpreter.invoke()
            logits = self.interpreter.get_tensor(self.output_details[0]["index"])
        
        # Sigmoid to get probabilities
        probs = 1.0 / (1.0 + np.exp(-logits.astype(np.float32)))
        return probs.squeeze()  # (5,)
    
    def predict(self, ecg: np.ndarray) -> dict:
        """
        Predict diagnostic classes for an ECG.
        
        Args:
            ecg: ECG signal (12, 1000) or (1000, 12)
        Returns:
            dict with class probabilities and binary predictions
        """
        probs = self.predict_raw(ecg)
        predictions = (probs >= self.threshold).astype(bool)
        
        return {
            "probabilities": {cls: float(p) for cls, p in zip(CLASSES, probs)},
            "predictions":   {cls: bool(pred) for cls, pred in zip(CLASSES, predictions)},
            "detected":      [cls for cls, pred in zip(CLASSES, predictions) if pred],
        }
    
    def benchmark(self, n_runs: int = 100) -> dict:
        """
        Benchmark inference latency.
        Returns mean, std, min, max latency in milliseconds.
        """
        dummy_ecg = np.random.randn(NUM_LEADS, SIGNAL_LENGTH).astype(np.float32)
        
        # Warm up
        for _ in range(5):
            self.predict_raw(dummy_ecg)
        
        times = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            self.predict_raw(dummy_ecg)
            times.append((time.perf_counter() - t0) * 1000)
        
        return {
            "mean_ms":   np.mean(times),
            "std_ms":    np.std(times),
            "min_ms":    np.min(times),
            "max_ms":    np.max(times),
            "n_runs":    n_runs,
            "quantized": self.is_quantized,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Demo / CLI
# ─────────────────────────────────────────────────────────────────────────────

def demo(model_path: str, norm_stats_dir: str = None):
    """Demonstrate inference with a synthetic ECG."""
    
    # Load normalization stats if available
    mean, std = None, None
    if norm_stats_dir:
        stats_dir = Path(norm_stats_dir)
        mean_path = stats_dir / "norm_mean.npy"
        std_path  = stats_dir / "norm_std.npy"
        if mean_path.exists():
            mean = np.load(mean_path)
            std  = np.load(std_path)
            print(f"Loaded normalization stats from {stats_dir}")
    
    reader = HeartReaderInference(model_path, norm_mean=mean, norm_std=std)
    
    # Simulate a 10-second 12-lead ECG at 100Hz
    print("\nGenerating synthetic ECG...")
    t = np.linspace(0, 10, SIGNAL_LENGTH)
    synthetic_ecg = np.zeros((NUM_LEADS, SIGNAL_LENGTH), dtype=np.float32)
    for i in range(NUM_LEADS):
        # Simulate cardiac signal: baseline + P wave + QRS + T wave + noise
        hr = 70  # bpm
        synthetic_ecg[i] = (
            0.1 * np.sin(2 * np.pi * 0.1 * t) +              # Baseline wander
            0.2 * np.exp(-((t % (60/hr) - 0.05*60/hr)**2 / 0.001)) +  # P wave
            1.0 * np.exp(-((t % (60/hr) - 0.15*60/hr)**2 / 0.0001)) + # R peak
            0.3 * np.exp(-((t % (60/hr) - 0.25*60/hr)**2 / 0.002)) +  # T wave
            0.02 * np.random.randn(SIGNAL_LENGTH)                       # Noise
        ).astype(np.float32)
    
    # Run inference
    print("\nRunning inference...")
    result = reader.predict(synthetic_ecg)
    
    print("\n" + "="*50)
    print("  HEART READER — ECG ANALYSIS RESULT")
    print("="*50)
    print("\n  Probabilities:")
    for cls, prob in result["probabilities"].items():
        bar = "█" * int(prob * 20) + "░" * (20 - int(prob * 20))
        flag = " ⚠️" if result["predictions"][cls] else ""
        print(f"  {cls:<6}: {bar} {prob:.3f}{flag}")
    
    if result["detected"]:
        print(f"\n  ⚠️  Detected conditions: {', '.join(result['detected'])}")
    else:
        print(f"\n  ✅ No abnormalities detected above threshold ({reader.threshold})")
    
    # Benchmark
    print("\n  Running latency benchmark (100 runs)...")
    bench = reader.benchmark(n_runs=100)
    print(f"  Latency: {bench['mean_ms']:.1f} ± {bench['std_ms']:.1f} ms")
    print(f"  Min: {bench['min_ms']:.1f} ms  |  Max: {bench['max_ms']:.1f} ms")
    print(f"  Quantized: {bench['quantized']}")
    
    return result, bench


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Heart Reader TFLite Inference")
    parser.add_argument("model_path",    type=str, help="Path to .tflite model")
    parser.add_argument("--stats-dir",   type=str, default=None,
                        help="Directory containing norm_mean.npy and norm_std.npy")
    parser.add_argument("--threshold",   type=float, default=0.5)
    args = parser.parse_args()
    
    demo(args.model_path, args.stats_dir)
