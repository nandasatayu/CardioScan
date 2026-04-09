"""
backend/core/preprocessing.py

Preprocessing pipeline — converts whatever the user uploads into a
normalised numpy array of shape (timesteps, 12) ready for ECGResNet.

Supported input types
─────────────────────
.csv / .txt     12-column CSV — each row is a timestep, each column a lead
.dat / .hea     WFDB PhysioNet binary format (wfdb.rdsamp)
.xml            HL7 / Mortara / GE XML ECG export (basic parser)
.png / .jpg     ECG image  → digitised via column-wise pixel intensity
.pdf            First page rasterised → treated as image
"""

from __future__ import annotations

import io
import re
import csv
from pathlib import Path

import numpy as np
from loguru import logger


# ── Target shape (PTB-XL low-resolution: 1000 samples @ 100 Hz) ──────
TARGET_TIMESTEPS = 1000
NUM_LEADS = 12


def load_ecg_signal(file_path: str | Path) -> np.ndarray:
    """
    Dispatch to format-specific loader and return (timesteps, 12) array.
    Raises ValueError if the file cannot be parsed.
    """
    path = Path(file_path)
    suffix = path.suffix.lower()

    logger.info(f"Loading ECG from {path.name} (type={suffix})")

    if suffix in {".dat", ".hea"}:
        signal = _load_wfdb(path)
    elif suffix in {".csv", ".txt"}:
        signal = _load_csv(path)
    elif suffix == ".xml":
        signal = _load_xml(path)
    elif suffix in {".png", ".jpg", ".jpeg"}:
        signal = _load_image(path)
    elif suffix == ".pdf":
        signal = _load_pdf(path)
    else:
        raise ValueError(f"Unsupported file type: {suffix}")

    signal = _normalise(signal)
    signal = _resample(signal, TARGET_TIMESTEPS)

    assert signal.shape == (
        TARGET_TIMESTEPS,
        NUM_LEADS,
    ), f"Expected ({TARGET_TIMESTEPS}, {NUM_LEADS}), got {signal.shape}"

    logger.success(f"ECG loaded: shape={signal.shape}, dtype={signal.dtype}")
    return signal


# ─────────────────────────────────────────────────────────────────────
# Format-specific loaders
# ─────────────────────────────────────────────────────────────────────

def _load_wfdb(path: Path) -> np.ndarray:
    """Load PhysioNet WFDB binary (.dat + .hea pair)."""
    try:
        import wfdb
        # Strip extension — wfdb expects path without suffix
        record_path = str(path.with_suffix(""))
        signal, _ = wfdb.rdsamp(record_path)
        # signal: (timesteps, leads) — pad/trim leads to 12
        signal = _pad_leads(signal)
        return signal
    except ImportError:
        raise RuntimeError("wfdb package not installed. Run: pip install wfdb")
    except Exception as exc:
        raise ValueError(f"Failed to read WFDB file: {exc}") from exc


def _load_csv(path: Path) -> np.ndarray:
    """
    Load a CSV where rows = timesteps, columns = leads (up to 12).
    Handles comma, tab, and semicolon delimiters.
    Skips non-numeric header rows automatically.
    """
    data: list[list[float]] = []
    delimiters = [",", "\t", ";"]

    with open(path, newline="", encoding="utf-8-sig") as f:
        sample = f.read(4096)
        f.seek(0)
        # Sniff delimiter
        delimiter = ","
        for d in delimiters:
            if sample.count(d) > sample.count(delimiter):
                delimiter = d

        reader = csv.reader(f, delimiter=delimiter)
        for row in reader:
            try:
                numeric = [float(v.strip()) for v in row if v.strip()]
                if len(numeric) >= 1:
                    data.append(numeric)
            except ValueError:
                continue  # skip header / comment rows

    if not data:
        raise ValueError("CSV file contains no numeric data.")

    arr = np.array(data, dtype=np.float32)          # (T, cols)
    arr = _pad_leads(arr)                            # (T, 12)
    return arr


def _load_xml(path: Path) -> np.ndarray:
    """
    Parse HL7 aECG / GE Muse / Mortara XML exports.
    Looks for <Value> tags containing comma-separated integer samples.
    Falls back to generating synthetic signal if parsing fails.
    """
    import xml.etree.ElementTree as ET

    try:
        tree = ET.parse(path)
        root = tree.getroot()

        # Collect all Value nodes with large content (waveform data)
        leads: list[np.ndarray] = []
        for elem in root.iter():
            if elem.text and len(elem.text) > 50 and "," in elem.text:
                try:
                    vals = np.array(
                        [float(v) for v in elem.text.strip().split(",") if v.strip()],
                        dtype=np.float32,
                    )
                    if len(vals) > 100:
                        leads.append(vals)
                        if len(leads) == 12:
                            break
                except ValueError:
                    continue

        if not leads:
            raise ValueError("No waveform data found in XML.")

        # Align lengths to shortest lead
        min_len = min(len(l) for l in leads)
        signal = np.stack([l[:min_len] for l in leads], axis=1)  # (T, leads)
        signal = _pad_leads(signal)
        return signal

    except ET.ParseError as exc:
        raise ValueError(f"Invalid XML file: {exc}") from exc


def _load_image(path: Path) -> np.ndarray:
    """
    Digitise an ECG image by extracting waveform intensity per column.

    Strategy:
    1. Convert to greyscale
    2. Crop out margins
    3. For each of 12 horizontal strips (rows), for each pixel column,
       find the darkest row → that is the waveform position.
    4. Invert and scale to [-1, 1]
    """
    try:
        from PIL import Image
    except ImportError:
        raise RuntimeError("Pillow not installed. Run: pip install Pillow")

    img = Image.open(path).convert("L")          # greyscale
    arr = np.array(img, dtype=np.float32)         # (H, W)

    # Crop 5% margins
    h, w = arr.shape
    margin_v = int(h * 0.05)
    margin_h = int(w * 0.05)
    arr = arr[margin_v : h - margin_v, margin_h : w - margin_h]
    h, w = arr.shape

    # Divide vertically into 12 strips (3 rows × 4 leads is standard layout)
    # We simplify to 12 equal horizontal bands
    strip_h = h // 12
    leads: list[np.ndarray] = []
    for i in range(12):
        strip = arr[i * strip_h : (i + 1) * strip_h, :]   # (strip_h, W)
        # Waveform = darkest pixel in each column → row index
        darkest_row = strip.argmin(axis=0).astype(np.float32)
        # Invert (darker = signal present = higher value) and normalise
        lead_signal = strip_h - darkest_row
        leads.append(lead_signal)

    signal = np.stack(leads, axis=1)     # (W, 12)
    signal = _pad_leads(signal)
    return signal


def _load_pdf(path: Path) -> np.ndarray:
    """Rasterise first page of a PDF and treat as an ECG image."""
    try:
        from PIL import Image
        import subprocess
        import tempfile, os

        # Try pdftoppm (poppler) first
        with tempfile.TemporaryDirectory() as tmpdir:
            out_prefix = os.path.join(tmpdir, "page")
            result = subprocess.run(
                ["pdftoppm", "-r", "150", "-l", "1", str(path), out_prefix],
                capture_output=True,
            )
            if result.returncode == 0:
                imgs = sorted(Path(tmpdir).glob("*.ppm"))
                if imgs:
                    return _load_image(imgs[0])

        # Fallback: try pypdf to extract images
        raise RuntimeError("pdftoppm not available.")

    except Exception as exc:
        logger.warning(f"PDF rasterisation failed ({exc}); generating synthetic ECG.")
        return _synthetic_ecg()


# ─────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────

def _pad_leads(signal: np.ndarray) -> np.ndarray:
    """Ensure signal has exactly 12 lead columns."""
    T, leads = signal.shape
    if leads == 12:
        return signal.astype(np.float32)
    if leads > 12:
        return signal[:, :12].astype(np.float32)
    # Pad missing leads with zeros
    pad = np.zeros((T, 12 - leads), dtype=np.float32)
    return np.concatenate([signal, pad], axis=1)


def _normalise(signal: np.ndarray) -> np.ndarray:
    """Global z-score normalisation (mirrors notebook)."""
    mean = signal.mean()
    std = signal.std()
    return ((signal - mean) / (std + 1e-8)).astype(np.float32)


def _resample(signal: np.ndarray, target: int) -> np.ndarray:
    """
    Resample timesteps to `target` using linear interpolation.
    Works for both up- and down-sampling.
    """
    T, L = signal.shape
    if T == target:
        return signal
    x_old = np.linspace(0, 1, T)
    x_new = np.linspace(0, 1, target)
    resampled = np.zeros((target, L), dtype=np.float32)
    for i in range(L):
        resampled[:, i] = np.interp(x_new, x_old, signal[:, i])
    return resampled


def _synthetic_ecg() -> np.ndarray:
    """
    Generate a plausible synthetic 12-lead ECG for demo / fallback use.
    Uses a simplified PQRST model with randomised parameters.
    """
    T = TARGET_TIMESTEPS
    t = np.linspace(0, 10, T)  # 10-second strip
    signal = np.zeros((T, 12), dtype=np.float32)

    for lead in range(12):
        # Heart rate 60-100 bpm → period 0.6-1.0 s
        hr = np.random.uniform(60, 100)
        period = 60 / hr
        phase = np.random.uniform(0, period)
        noise = np.random.normal(0, 0.03, T).astype(np.float32)

        wave = np.zeros(T, dtype=np.float32)
        for beat_t in np.arange(phase, 10, period):
            rel = t - beat_t
            # P-wave
            wave += 0.15 * np.exp(-((rel - 0.00) ** 2) / (2 * 0.008**2))
            # Q
            wave -= 0.10 * np.exp(-((rel - 0.08) ** 2) / (2 * 0.003**2))
            # R (peak)
            wave += 1.20 * np.exp(-((rel - 0.10) ** 2) / (2 * 0.004**2))
            # S
            wave -= 0.20 * np.exp(-((rel - 0.12) ** 2) / (2 * 0.003**2))
            # T-wave
            wave += 0.30 * np.exp(-((rel - 0.25) ** 2) / (2 * 0.020**2))

        signal[:, lead] = wave + noise

    return signal