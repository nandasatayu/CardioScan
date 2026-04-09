#  CardioScan: AI-Powered ECG Analysis

CardioScan is a full-stack web application designed to automatically analyze 12-lead ECG recordings and detect cardiac arrhythmias. It uses a custom PyTorch ResNet model paired with MC-Dropout inference to provide both diagnostic predictions and epistemic uncertainty estimates.

##  Features
* **Full-Stack Interface:** Clean, responsive vanilla HTML/CSS/JS frontend served dynamically.
* **Robust API:** Fast, type-checked Python backend powered by FastAPI.
* **AI Diagnostics:** Uses `ECGResNet` to classify ECG signals into 5 distinct cardiac classes.
* **Uncertainty Estimation:** Implements Monte Carlo Dropout (MC-Dropout) to calculate model confidence and epistemic uncertainty.
* **Automated Reporting:** Generates downloadable, clinical-grade PDF reports using ReportLab.

##  Project Structure

```text
.
├── backend/
│   ├── api/          # FastAPI routers and Pydantic schemas
│   ├── core/         # Config, signal preprocessing, and PDF generator
│   ├── models/       # PyTorch ResNet architecture and Inference Engine
│   └── main.py       # FastAPI application factory
├── frontend/
│   ├── static/js/    # API client and UI interactions
│   └── templates/    # HTML pages (Index, Upload, Report)
├── scripts/          # Utility scripts (e.g., model conversion)
├── .env              # Environment configurations (ignored by git)
├── requirements.txt  # Python dependencies
└── README.md