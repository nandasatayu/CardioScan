"""
backend/models/inference.py

Singleton model loader + MC-Dropout inference engine.

MC-Dropout (from notebook):
  - Keep model.train() during inference so Dropout stays active.
  - Run T=50 forward passes.
  - Mean  → class probabilities.
  - Variance → per-class epistemic uncertainty.
"""

from __future__ import annotations

import numpy as np
import torch
from loguru import logger
from pathlib import Path

from backend.models.ecg_resnet import ECGResNet
from backend.core.config import settings


class ModelInference:
    """
    Wraps ECGResNet with MC-Dropout uncertainty estimation.

    Usage
    -----
    inference = ModelInference()
    mean, variance = inference.predict(signal_array)   # numpy (T, 12)
    """

    _instance: ModelInference | None = None

    def __new__(cls) -> "ModelInference":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._loaded = False
        return cls._instance

    def load(self) -> None:
        """Load weights from disk. Called once at app startup."""
        if self._loaded:
            return

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Loading ECGResNet on {self.device}")

        self.model = ECGResNet(num_classes=settings.num_classes).to(self.device)

        weight_path = Path(settings.model_path)
        if weight_path.exists():
            state = torch.load(weight_path, map_location=self.device, weights_only=True)
            self.model.load_state_dict(state)
            logger.success(f"Weights loaded from {weight_path}")
        else:
            logger.warning(
                f"Weight file not found at {weight_path}. "
                "Running with random weights (demo mode)."
            )

        self.num_classes = settings.num_classes
        self.T = settings.mc_dropout_samples
        self.threshold = settings.confidence_threshold
        self.labels = ECGResNet.CLASS_LABELS
        self._loaded = True

    # ─────────────────────────────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────────────────────────────

    def predict(
        self, signal: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Run MC-Dropout inference on a single ECG signal.

        Parameters
        ----------
        signal : np.ndarray  shape (timesteps, 12)
            Normalised 12-lead ECG signal.

        Returns
        -------
        mean       : np.ndarray  shape (num_classes,)
        uncertainty: np.ndarray  shape (num_classes,)
        """
        assert self._loaded, "Call .load() before .predict()"

        # Normalise (same as notebook: global z-score)
        signal = (signal - signal.mean()) / (signal.std() + 1e-8)

        # Add batch dimension → (1, timesteps, 12)
        x = torch.tensor(signal, dtype=torch.float32).unsqueeze(0).to(self.device)

        # MC-Dropout: keep train() mode so Dropout is active
        self.model.train()
        preds = []
        with torch.no_grad():
            for _ in range(self.T):
                preds.append(self.model(x).cpu().numpy())

        preds = np.array(preds)          # (T, 1, num_classes)
        preds = preds[:, 0, :]           # (T, num_classes)

        mean = preds.mean(axis=0)        # (num_classes,)
        variance = preds.var(axis=0)     # (num_classes,)

        return mean, variance

    def decode_predictions(
        self,
        mean: np.ndarray,
        variance: np.ndarray,
    ) -> list[dict]:
        """
        Convert raw model outputs → list of class result dicts.

        Returns
        -------
        list of {
            label, probability, uncertainty,
            predicted (bool), confidence_pct, uncertainty_pct
        }
        """
        results = []
        for i, label in enumerate(self.labels):
            prob = float(mean[i])
            unc = float(variance[i])
            results.append(
                {
                    "label": label,
                    "label_full": _LABEL_FULL[label],
                    "probability": round(prob, 4),
                    "uncertainty": round(unc, 4),
                    "predicted": prob >= self.threshold,
                    "confidence_pct": round(prob * 100, 1),
                    "uncertainty_pct": round(unc * 100, 1),
                }
            )
        # Sort highest probability first
        results.sort(key=lambda r: r["probability"], reverse=True)
        return results


# ── Human-readable class names ────────────────────────────────────────
_LABEL_FULL = {
    "CD":   "Conduction Disturbance",
    "HYP":  "Hypertrophy",
    "MI":   "Myocardial Infarction",
    "NORM": "Normal ECG",
    "STTC": "ST/T-Change (Arrhythmia / Ischaemia)",
}

# ── Module-level singleton ────────────────────────────────────────────
inference_engine = ModelInference()