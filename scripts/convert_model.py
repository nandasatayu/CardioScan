"""
scripts/convert_model.py

Copy your trained ecg_resnet_model.pth into the correct location
and verify it loads cleanly into the production architecture.

Usage:
    python scripts/convert_model.py --input /path/to/ecg_resnet_model.pth
"""

import argparse
import shutil
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(description="Validate & install CardioScan model weights")
    parser.add_argument("--input", required=True, help="Path to ecg_resnet_model.pth")
    parser.add_argument("--output", default="backend/models/weights/ecg_resnet_model.pth",
                        help="Destination path (default: backend/models/weights/)")
    parser.add_argument("--num-classes", type=int, default=5)
    args = parser.parse_args()

    src = Path(args.input)
    dst = Path(args.output)

    if not src.exists():
        print(f"❌ Source file not found: {src}")
        return 1

    # ── Load and validate ──────────────────────────────────────────
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from backend.models.ecg_resnet import ECGResNet

    print(f"Loading state dict from {src}…")
    state = torch.load(src, map_location="cpu")

    model = ECGResNet(num_classes=args.num_classes)
    model.load_state_dict(state)
    model.eval()

    # Quick forward pass sanity check
    dummy = torch.zeros(1, 1000, 12)
    with torch.no_grad():
        out = model(dummy)

    assert out.shape == (1, args.num_classes), f"Unexpected output shape: {out.shape}"
    assert (out >= 0).all() and (out <= 1).all(), "Outputs outside [0, 1]"

    print(f"✅ Model validated. Output shape: {out.shape}")
    print(f"   Output (random weights): {out.detach().numpy()}")

    # ── Copy to destination ────────────────────────────────────────
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    print(f"✅ Weights installed: {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())