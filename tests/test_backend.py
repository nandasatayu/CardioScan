"""
tests/test_backend.py
pytest test suite — covers preprocessing, inference, and API endpoints.

Run:
    pytest tests/ -v
"""

import io
import json
import numpy as np
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient


# ─────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def synthetic_signal():
    """A clean (1000, 12) float32 ECG signal for testing."""
    rng = np.random.default_rng(42)
    return rng.standard_normal((1000, 12)).astype(np.float32)


@pytest.fixture(scope="session")
def fake_csv_file(tmp_path_factory, synthetic_signal):
    """Write a 1000×12 CSV to a temp file."""
    p = tmp_path_factory.mktemp("uploads") / "ecg_test.csv"
    np.savetxt(p, synthetic_signal, delimiter=",", fmt="%.6f")
    return p


@pytest.fixture(scope="session")
def client():
    """TestClient with model loading mocked out."""
    # Mock the model load so we don't need the weight file
    with patch("backend.models.inference.ModelInference.load"):
        from backend.main import app
        with TestClient(app) as c:
            yield c


# ─────────────────────────────────────────────────────────────────────
# Unit tests — preprocessing
# ─────────────────────────────────────────────────────────────────────

class TestPreprocessing:

    def test_csv_loading(self, fake_csv_file):
        from backend.core.preprocessing import load_ecg_signal
        signal = load_ecg_signal(fake_csv_file)
        assert signal.shape == (1000, 12)
        assert signal.dtype == np.float32

    def test_csv_normalisation(self, fake_csv_file):
        from backend.core.preprocessing import load_ecg_signal
        signal = load_ecg_signal(fake_csv_file)
        # After normalisation mean ≈ 0, std ≈ 1
        assert abs(signal.mean()) < 0.5
        assert 0.1 < signal.std() < 3.0

    def test_synthetic_ecg_shape(self):
        from backend.core.preprocessing import _synthetic_ecg
        sig = _synthetic_ecg()
        assert sig.shape == (1000, 12)
        assert sig.dtype == np.float32

    def test_resample_up(self):
        from backend.core.preprocessing import _resample
        sig = np.random.randn(500, 12).astype(np.float32)
        out = _resample(sig, 1000)
        assert out.shape == (1000, 12)

    def test_resample_down(self):
        from backend.core.preprocessing import _resample
        sig = np.random.randn(2000, 12).astype(np.float32)
        out = _resample(sig, 1000)
        assert out.shape == (1000, 12)

    def test_pad_leads_too_few(self):
        from backend.core.preprocessing import _pad_leads
        sig = np.random.randn(1000, 8).astype(np.float32)
        out = _pad_leads(sig)
        assert out.shape == (1000, 12)

    def test_pad_leads_too_many(self):
        from backend.core.preprocessing import _pad_leads
        sig = np.random.randn(1000, 15).astype(np.float32)
        out = _pad_leads(sig)
        assert out.shape == (1000, 12)

    def test_unsupported_extension(self, tmp_path):
        from backend.core.preprocessing import load_ecg_signal
        p = tmp_path / "ecg.xyz"
        p.write_text("not a real format")
        with pytest.raises(ValueError, match="Unsupported file type"):
            load_ecg_signal(p)


# ─────────────────────────────────────────────────────────────────────
# Unit tests — model
# ─────────────────────────────────────────────────────────────────────

class TestECGResNet:

    def test_forward_pass(self, synthetic_signal):
        import torch
        from backend.models.ecg_resnet import ECGResNet
        model = ECGResNet(num_classes=5)
        x = torch.tensor(synthetic_signal).unsqueeze(0)  # (1, 1000, 12)
        with torch.no_grad():
            out = model(x)
        assert out.shape == (1, 5)
        assert (out >= 0).all() and (out <= 1).all(), "Sigmoid output must be in [0,1]"

    def test_output_range(self, synthetic_signal):
        import torch
        from backend.models.ecg_resnet import ECGResNet
        model = ECGResNet(num_classes=5)
        x = torch.tensor(synthetic_signal).unsqueeze(0)
        out = model(x)
        assert out.min().item() >= 0.0
        assert out.max().item() <= 1.0

    def test_class_labels(self):
        from backend.models.ecg_resnet import ECGResNet
        assert len(ECGResNet.CLASS_LABELS) == 5
        assert "NORM" in ECGResNet.CLASS_LABELS


class TestInference:

    def test_mc_dropout_shapes(self, synthetic_signal):
        from backend.models.inference import ModelInference
        engine = ModelInference()
        # Load without real weights
        with patch.object(engine, "_loaded", True), \
             patch.object(engine, "model") as mock_model, \
             patch.object(engine, "device", "cpu"), \
             patch.object(engine, "T", 10), \
             patch.object(engine, "threshold", 0.5), \
             patch.object(engine, "labels", ["CD","HYP","MI","NORM","STTC"]):
            import torch
            fake_out = torch.rand(1, 5)
            mock_model.return_value = fake_out
            mean, variance = engine.predict(synthetic_signal)
        assert mean.shape == (5,)
        assert variance.shape == (5,)

    def test_decode_predictions_length(self):
        from backend.models.inference import ModelInference
        engine = ModelInference()
        mean = np.array([0.8, 0.3, 0.1, 0.05, 0.6], dtype=np.float32)
        variance = np.array([0.02, 0.01, 0.005, 0.001, 0.03], dtype=np.float32)

        with patch.object(engine, "labels", ["CD","HYP","MI","NORM","STTC"]), \
             patch.object(engine, "threshold", 0.5):
            results = engine.decode_predictions(mean, variance)

        assert len(results) == 5
        # Sorted by probability descending
        probs = [r["probability"] for r in results]
        assert probs == sorted(probs, reverse=True)

    def test_decode_predictions_predicted_flag(self):
        from backend.models.inference import ModelInference
        engine = ModelInference()
        mean = np.array([0.9, 0.2, 0.1, 0.05, 0.6], dtype=np.float32)
        variance = np.zeros(5, dtype=np.float32)

        with patch.object(engine, "labels", ["CD","HYP","MI","NORM","STTC"]), \
             patch.object(engine, "threshold", 0.5):
            results = engine.decode_predictions(mean, variance)

        predicted = [r["label"] for r in results if r["predicted"]]
        assert "CD" in predicted
        assert "STTC" in predicted
        assert "MI" not in predicted


# ─────────────────────────────────────────────────────────────────────
# Integration tests — API
# ─────────────────────────────────────────────────────────────────────

class TestHealthEndpoint:

    def test_health_returns_200(self, client):
        r = client.get("/health")
        assert r.status_code == 200

    def test_health_schema(self, client):
        r = client.get("/health")
        data = r.json()
        assert "status" in data
        assert "model_loaded" in data
        assert "version" in data


class TestAnalyseEndpoint:

    def _make_csv_bytes(self):
        """Generate a minimal valid 12-lead CSV."""
        rng = np.random.default_rng(0)
        signal = rng.standard_normal((200, 12)).astype(np.float32)
        buf = io.StringIO()
        for row in signal:
            buf.write(",".join(f"{v:.4f}" for v in row) + "\n")
        return buf.getvalue().encode()

    def test_analyse_csv_success(self, client):
        csv_bytes = self._make_csv_bytes()

        # Patch inference to avoid needing real weights
        fake_preds = [
            {"label": lbl, "label_full": lbl, "probability": p, "uncertainty": 0.01,
             "predicted": p > 0.5, "confidence_pct": p*100, "uncertainty_pct": 1.0}
            for lbl, p in zip(["CD","HYP","MI","NORM","STTC"],
                               [0.8, 0.3, 0.1, 0.05, 0.6])
        ]
        with patch("backend.api.routes.load_ecg_signal") as mock_load, \
             patch("backend.api.routes.inference_engine") as mock_eng, \
             patch("backend.api.routes.generate_pdf_report") as mock_pdf:

            mock_load.return_value = np.zeros((1000, 12), dtype=np.float32)
            mock_eng.predict.return_value = (np.array([0.8,0.3,0.1,0.05,0.6]),
                                              np.zeros(5))
            mock_eng.decode_predictions.return_value = fake_preds
            mock_pdf.return_value = Path("/tmp/REP-TEST.pdf")

            r = client.post(
                "/api/analyse",
                files={"file": ("test.csv", csv_bytes, "text/csv")},
                data={"patient": json.dumps({"firstName": "Test", "lastName": "User"})},
            )

        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "success"
        assert "report_id" in body
        assert "predictions" in body
        assert len(body["predictions"]) == 5

    def test_analyse_invalid_extension(self, client):
        r = client.post(
            "/api/analyse",
            files={"file": ("ecg.xyz", b"garbage", "application/octet-stream")},
            data={"patient": "{}"},
        )
        assert r.status_code == 400

    def test_analyse_missing_file(self, client):
        r = client.post("/api/analyse", data={"patient": "{}"})
        assert r.status_code == 422  # FastAPI validation error


class TestReportEndpoint:

    def test_report_not_found(self, client):
        r = client.get("/api/report/NONEXISTENT-ID")
        assert r.status_code == 404

    def test_list_reports(self, client):
        r = client.get("/api/reports")
        assert r.status_code == 200
        data = r.json()
        assert "count" in data
        assert "reports" in data