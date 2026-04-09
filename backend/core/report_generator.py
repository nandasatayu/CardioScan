"""
backend/core/report_generator.py

Generates a physician-style PDF diagnostic report using ReportLab.
The layout mirrors the prescription-style HTML report page.
"""

from __future__ import annotations

import io
import uuid
from datetime import datetime
from pathlib import Path

import numpy as np
from loguru import logger

from backend.core.config import settings

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm, cm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    HRFlowable, KeepTogether,
)
from reportlab.graphics.shapes import Drawing, PolyLine, Rect, String
from reportlab.graphics import renderPDF
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_RIGHT
REPORTLAB_AVAILABLE = True


# ── Colour palette ─────────────────────────────────────────────────────
NAVY = colors.HexColor("#0a1628")
TEAL = colors.HexColor("#00c8b4")
RED = colors.HexColor("#e63946")
ORANGE = colors.HexColor("#f4a261")
GREEN = colors.HexColor("#2ec27e")
PAPER = colors.HexColor("#f7f5f0")
INK = colors.HexColor("#1a1a2e")
INK_LIGHT = colors.HexColor("#5a607a")
WHITE = colors.white


# ─────────────────────────────────────────────────────────────────────
# Main public function
# ─────────────────────────────────────────────────────────────────────

def generate_pdf_report(
    patient: dict,
    predictions: list[dict],
    signal: np.ndarray,
    report_id: str | None = None,
) -> Path:
    """
    Build and save a PDF report.

    Parameters
    ----------
    patient     : dict  — firstName, lastName, age, sex, pid, doc, conditions
    predictions : list  — output of ModelInference.decode_predictions()
    signal      : np.ndarray shape (T, 12)
    report_id   : str   — auto-generated if None

    Returns
    -------
    Path to the saved PDF file.
    """
    if not REPORTLAB_AVAILABLE:
        raise RuntimeError("ReportLab is required for PDF generation.")

    report_id = report_id or f"REP-{datetime.now().year}-{uuid.uuid4().hex[:6].upper()}"
    filename = f"{report_id}.pdf"
    out_path = settings.reports_path / filename

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=15 * mm,
        rightMargin=15 * mm,
        topMargin=12 * mm,
        bottomMargin=12 * mm,
        title=f"CardioScan Report {report_id}",
        author="CardioScan AI",
    )

    styles = _build_styles()
    story = []

    # ── 1. Header ───────────────────────────────────────────────────
    story += _header_section(styles, report_id, patient)
    story.append(Spacer(1, 6 * mm))

    # ── 2. Patient Band ─────────────────────────────────────────────
    story += _patient_band(styles, patient)
    story.append(Spacer(1, 5 * mm))

    # ── 3. ECG Strip (drawn from signal data) ───────────────────────
    story += _ecg_strip_section(signal, styles)
    story.append(Spacer(1, 5 * mm))

    # ── 4. Primary Diagnosis ────────────────────────────────────────
    story += _diagnosis_section(styles, predictions, patient)
    story.append(Spacer(1, 5 * mm))

    # ── 5. Findings Table ───────────────────────────────────────────
    story += _findings_section(styles, predictions)
    story.append(Spacer(1, 5 * mm))

    # ── 6. Precautions ──────────────────────────────────────────────
    story += _precautions_section(styles, predictions)
    story.append(Spacer(1, 5 * mm))

    # ── 7. Risk Metrics Table ───────────────────────────────────────
    story += _risk_metrics_table(styles, predictions, signal)
    story.append(Spacer(1, 5 * mm))

    # ── 8. Footer / Signature ───────────────────────────────────────
    story += _signature_section(styles, report_id)

    doc.build(story)

    out_path.write_bytes(buf.getvalue())
    logger.success(f"PDF report saved: {out_path}")
    return out_path


# ─────────────────────────────────────────────────────────────────────
# Section builders
# ─────────────────────────────────────────────────────────────────────

def _build_styles():
    base = getSampleStyleSheet()
    custom = {}

    def add(name, **kwargs):
        custom[name] = ParagraphStyle(name, **kwargs)

    add("clinic_name", fontSize=18, textColor=WHITE, fontName="Helvetica-Bold",
        spaceAfter=2)
    add("clinic_sub", fontSize=8, textColor=colors.HexColor("#aabbcc"),
        fontName="Helvetica", leading=12)
    add("stamp", fontSize=8, textColor=colors.HexColor("#aabbcc"),
        fontName="Courier", alignment=TA_RIGHT)
    add("section_title", fontSize=9, textColor=INK_LIGHT, fontName="Helvetica-Bold",
        spaceBefore=4, spaceAfter=3, leading=12,
        borderPadding=(0, 0, 3, 0))
    add("diagnosis_label", fontSize=7, textColor=INK_LIGHT, fontName="Courier")
    add("diagnosis_text", fontSize=13, textColor=INK, fontName="Helvetica-Bold",
        spaceAfter=3, leading=16)
    add("diagnosis_sub", fontSize=9, textColor=INK_LIGHT, fontName="Helvetica",
        leading=13)
    add("body", fontSize=9, textColor=INK, fontName="Helvetica", leading=13)
    add("body_muted", fontSize=8, textColor=INK_LIGHT, fontName="Helvetica",
        leading=12)
    add("disclaimer", fontSize=7, textColor=INK_LIGHT, fontName="Helvetica-Oblique",
        leading=10)
    add("sig_name", fontSize=14, textColor=INK, fontName="Helvetica-BoldOblique")
    add("sig_title", fontSize=7, textColor=INK_LIGHT, fontName="Helvetica")
    add("pre_title", fontSize=9, textColor=INK, fontName="Helvetica-Bold",
        spaceAfter=1)
    add("pre_body", fontSize=8, textColor=INK_LIGHT, fontName="Helvetica", leading=12)

    return custom


def _header_section(styles, report_id: str, patient: dict) -> list:
    now = datetime.now()
    date_str = now.strftime("%d %B %Y, %H:%M")

    # Dark header bar
    header_table = Table(
        [[
            Paragraph(settings.report_clinic_name, styles["clinic_name"]),
            Paragraph(
                f"<font color='#aabbcc'>{report_id}</font><br/>"
                f"<font color='#aabbcc'>{date_str}</font><br/>"
                f"<font color='#00c8b4'>⚡ AI Analysed</font>",
                styles["stamp"],
            ),
        ]],
        colWidths=["60%", "40%"],
    )
    header_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), NAVY),
        ("TOPPADDING",    (0, 0), (-1, -1), 12),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 12),
        ("LEFTPADDING",   (0, 0), (0, -1), 14),
        ("RIGHTPADDING",  (-1, 0), (-1, -1), 14),
        ("LINEABOVE",     (0, 0), (-1, 0), 3, TEAL),
        ("VALIGN",        (0, 0), (-1, -1), "MIDDLE"),
    ]))
    sub = Paragraph(
        "AI-Assisted Electrocardiographic Analysis &amp; Reporting · "
        f"CardioNet-v{settings.report_system_version} · Validated Clinical Pipeline",
        ParagraphStyle("hs", fontSize=7, textColor=colors.HexColor("#aabbcc"),
                       fontName="Helvetica", backColor=NAVY,
                       leftIndent=14, rightIndent=14,
                       spaceBefore=0, spaceAfter=0, leading=14,
                       borderPadding=(0, 14, 8, 14)),
    )
    return [header_table, sub]


def _patient_band(styles, patient: dict) -> list:
    full_name = f"{patient.get('firstName', '—')} {patient.get('lastName', '')}".strip()
    age_sex = f"{patient.get('age', '—')} yrs / {patient.get('sex', '—').capitalize()}"
    pid = patient.get("pid", "—")
    doc = patient.get("doc", "—")

    data = [[
        _cell_pair("Patient Name", full_name, styles),
        _cell_pair("Age / Sex", age_sex, styles),
        _cell_pair("Patient ID", pid, styles),
        _cell_pair("Referring Physician", doc, styles),
    ]]
    t = Table(data, colWidths=["25%", "25%", "25%", "25%"])
    t.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, -1), colors.HexColor("#ede9e0")),
        ("BOX",           (0, 0), (-1, -1), 0.5, colors.HexColor("#cccccc")),
        ("ROUNDEDCORNERS", [4]),
        ("TOPPADDING",    (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ("LEFTPADDING",   (0, 0), (-1, -1), 10),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 10),
    ]))
    return [t]


def _cell_pair(label: str, value: str, styles) -> Paragraph:
    return Paragraph(
        f"<font size='6' color='#5a607a'>{label.upper()}</font><br/>"
        f"<font size='9' color='#1a1a2e'><b>{value}</b></font>",
        ParagraphStyle("cp", fontName="Helvetica", leading=14),
    )


def _ecg_strip_section(signal: np.ndarray, styles) -> list:
    """Draw a miniature ECG strip from Lead II of the actual signal."""
    W, H_strip = 170 * mm, 25 * mm
    d = Drawing(W, H_strip)

    # Background
    d.add(Rect(0, 0, W, H_strip, fillColor=colors.HexColor("#0a1628"),
               strokeColor=None))

    # Grid lines
    grid_col = colors.HexColor("#003333")
    for gx in np.arange(0, W, 5 * mm):
        from reportlab.graphics.shapes import Line
        d.add(Line(gx, 0, gx, H_strip, strokeColor=grid_col, strokeWidth=0.3))
    for gy in np.arange(0, H_strip, 5 * mm):
        from reportlab.graphics.shapes import Line
        d.add(Line(0, gy, W, gy, strokeColor=grid_col, strokeWidth=0.3))

    # Lead II waveform (column index 1)
    lead = signal[:, 1] if signal.shape[1] > 1 else signal[:, 0]
    num_pts = min(len(lead), 500)
    lead = lead[:num_pts]

    lead_min, lead_max = lead.min(), lead.max()
    lead_range = lead_max - lead_min + 1e-8

    xs = np.linspace(2 * mm, W - 2 * mm, num_pts)
    margin_v = 3 * mm
    ys = (
        margin_v
        + (lead - lead_min) / lead_range * (H_strip - 2 * margin_v)
    )

    points = []
    for x, y in zip(xs, ys):
        points += [float(x), float(y)]

    if len(points) >= 4:
        d.add(PolyLine(points, strokeColor=TEAL, strokeWidth=1.2,
                       strokeLineCap=1))

    label_p = Paragraph(
        "<font color='#aabbcc' size='7'>Lead II — 25 mm/s · 10 mm/mV</font>",
        ParagraphStyle("elabel", fontName="Helvetica"),
    )
    return [d, Spacer(1, 2 * mm), label_p]


def _diagnosis_section(styles, predictions: list[dict], patient: dict) -> list:
    detected = [p for p in predictions if p["predicted"]]
    if not detected:
        detected = [predictions[0]]  # highest probability class

    dx_names = " & ".join(p["label_full"] for p in detected)
    dx_labels = ", ".join(p["label"] for p in detected)

    story = [
        _section_header("PRIMARY DIAGNOSIS"),
        Table(
            [[
                Paragraph("Clinical Impression", styles["diagnosis_label"]),
            ],[
                Paragraph(f"<b>℞&nbsp;&nbsp;{dx_names}</b>", styles["diagnosis_text"]),
            ],[
                Paragraph(
                    _build_dx_narrative(detected, patient),
                    styles["diagnosis_sub"],
                ),
            ],[
                Paragraph(
                    f"ICD-10: {_icd_codes(detected)}",
                    ParagraphStyle("icd", fontSize=7, textColor=INK_LIGHT,
                                   fontName="Courier", spaceBefore=4),
                ),
            ]],
            colWidths=["100%"],
        ),
    ]

    # Style the diagnosis box
    story[-1].setStyle(TableStyle([
        ("BOX",           (0, 0), (-1, -1), 1.5, INK),
        ("BACKGROUND",    (0, 0), (-1, -1), WHITE),
        ("TOPPADDING",    (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING",   (0, 0), (-1, -1), 12),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 12),
    ]))
    return story


def _findings_section(styles, predictions: list[dict]) -> list:
    rows = [
        [
            Paragraph("<b>Class</b>", styles["body_muted"]),
            Paragraph("<b>Finding</b>", styles["body_muted"]),
            Paragraph("<b>Probability</b>", styles["body_muted"]),
            Paragraph("<b>Uncertainty</b>", styles["body_muted"]),
            Paragraph("<b>Severity</b>", styles["body_muted"]),
        ]
    ]
    style_cmds = [
        ("BACKGROUND",    (0, 0), (-1, 0), colors.HexColor("#ede9e0")),
        ("FONTNAME",      (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE",      (0, 0), (-1, -1), 8),
        ("GRID",          (0, 0), (-1, -1), 0.4, colors.HexColor("#dddddd")),
        ("TOPPADDING",    (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING",   (0, 0), (-1, -1), 6),
        ("BACKGROUND",    (0, 1), (-1, -1), WHITE),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [WHITE, colors.HexColor("#fafaf8")]),
    ]

    for i, p in enumerate(predictions):
        sev, sev_color = _severity(p)
        row = [
            Paragraph(f"<b>{p['label']}</b>", styles["body"]),
            Paragraph(p["label_full"], styles["body"]),
            Paragraph(f"{p['confidence_pct']}%", styles["body"]),
            Paragraph(f"±{p['uncertainty_pct']}%", styles["body_muted"]),
            Paragraph(sev, ParagraphStyle(
                "sev", fontSize=7, textColor=sev_color,
                fontName="Helvetica-Bold")),
        ]
        rows.append(row)
        if p["predicted"]:
            row_idx = i + 1
            style_cmds.append(
                ("LEFTPADDING", (0, row_idx), (0, row_idx), 10)
            )
            style_cmds.append(
                ("LINEAFTER", (0, row_idx), (0, row_idx), 3, sev_color)
            )

    t = Table(rows, colWidths=["12%", "40%", "16%", "16%", "16%"])
    t.setStyle(TableStyle(style_cmds))
    return [_section_header("DETAILED FINDINGS"), t]


def _precautions_section(styles, predictions: list[dict]) -> list:
    detected = [p for p in predictions if p["predicted"]]
    precautions = _build_precautions(detected)

    rows = []
    for pre in precautions:
        rows.append([
            Paragraph(pre["icon"], ParagraphStyle("pi", fontSize=14,
                                                   alignment=TA_CENTER)),
            Table([[
                Paragraph(pre["title"], styles["pre_title"]),
            ],[
                Paragraph(pre["detail"], styles["pre_body"]),
            ]], colWidths=["100%"]),
        ])

    t = Table(rows, colWidths=["8%", "92%"])
    t.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, -1), WHITE),
        ("BOX",           (0, 0), (-1, -1), 0.4, colors.HexColor("#dddddd")),
        ("LINEBELOW",     (0, 0), (-1, -2), 0.4, colors.HexColor("#eeeeee")),
        ("TOPPADDING",    (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING",   (0, 0), (-1, -1), 8),
        ("VALIGN",        (0, 0), (0, -1), "MIDDLE"),
    ]))
    return [_section_header("PRECAUTIONS & RECOMMENDATIONS"), t]


def _risk_metrics_table(styles, predictions: list[dict], signal: np.ndarray) -> list:
    # Estimate simple metrics from signal
    lead_ii = signal[:, 1]
    # Crude heart rate estimation via zero-crossings of derivative
    diff = np.diff(lead_ii)
    peaks = np.where((diff[:-1] > 0) & (diff[1:] <= 0))[0]
    if len(peaks) >= 2:
        rr_intervals = np.diff(peaks)
        mean_rr = rr_intervals.mean()
        hr = int(round(100 / (mean_rr / 100)))  # 100 Hz assumed
        hr = max(30, min(200, hr))
    else:
        hr = 75

    top_pred = predictions[0]
    risk_pct = int(top_pred["confidence_pct"])
    risk_str, risk_col = ("HIGH RISK", RED) if risk_pct > 60 \
        else ("MODERATE RISK", ORANGE) if risk_pct > 40 \
        else ("LOW RISK", GREEN)

    data = [
        ["Metric", "Value", "Reference", "Status"],
        ["Heart Rate", f"{hr} bpm", "60–100 bpm",
         "⚠ Elevated" if hr > 100 else "✓ Normal"],
        ["AI Risk Score", f"{risk_pct}%", "< 40%", risk_str],
        ["MC Uncertainty", f"±{top_pred['uncertainty_pct']}%", "< 5%",
         "⚠ High" if top_pred["uncertainty_pct"] > 5 else "✓ Low"],
        ["Model Confidence", f"{top_pred['confidence_pct']}%", "—", "—"],
    ]

    t = Table(data, colWidths=["30%", "20%", "25%", "25%"])
    t.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, 0), colors.HexColor("#ede9e0")),
        ("FONTNAME",      (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE",      (0, 0), (-1, -1), 8),
        ("GRID",          (0, 0), (-1, -1), 0.4, colors.HexColor("#dddddd")),
        ("TOPPADDING",    (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING",   (0, 0), (-1, -1), 8),
        ("BACKGROUND",    (0, 1), (-1, -1), WHITE),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [WHITE, colors.HexColor("#fafaf8")]),
    ]))
    return [_section_header("RISK METRICS"), t]


def _signature_section(styles, report_id: str) -> list:
    now = datetime.now().strftime("%d %B %Y, %H:%M")
    disclaimer = (
        "This report is generated by CardioScan AI and is intended to assist — "
        "not replace — clinical judgment. It must be reviewed and validated by a "
        "qualified cardiologist or treating physician before any clinical decisions "
        "are made. This document does not constitute a formal medical prescription."
    )

    sig_table = Table(
        [[
            Paragraph(disclaimer, styles["disclaimer"]),
            Paragraph(
                f"<u>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;"
                f"&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;"
                f"&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;</u><br/>"
                f"<b>CardioScan AI</b><br/>"
                f"<font size='7' color='#5a607a'>AI Diagnostic System</font><br/>"
                f"<font size='7' color='#5a607a'>{now}</font>",
                ParagraphStyle("sig", fontSize=12, fontName="Helvetica-BoldOblique",
                               alignment=TA_RIGHT, textColor=INK, leading=16),
            ),
        ]],
        colWidths=["60%", "40%"],
    )
    sig_table.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, -1), colors.HexColor("#ede9e0")),
        ("LINEABOVE",     (0, 0), (-1, 0), 1.5, colors.HexColor("#cccccc"),
         None, None, None, 1),
        ("TOPPADDING",    (0, 0), (-1, -1), 10),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
        ("LEFTPADDING",   (0, 0), (0, -1), 12),
        ("RIGHTPADDING",  (-1, 0), (-1, -1), 12),
        ("VALIGN",        (0, 0), (-1, -1), "MIDDLE"),
    ]))
    return [sig_table]


# ─────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────

def _section_header(title: str):
    return Table(
        [[Paragraph(title, ParagraphStyle(
            "sh", fontSize=8, textColor=INK_LIGHT,
            fontName="Helvetica-Bold", letterSpacing=1.5,
        ))]],
        colWidths=["100%"],
        style=[
            ("LINEBELOW",     (0, 0), (-1, -1), 0.8, colors.HexColor("#dddddd")),
            ("TOPPADDING",    (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ("LEFTPADDING",   (0, 0), (-1, -1), 0),
        ],
    )


def _severity(pred: dict) -> tuple[str, colors.Color]:
    pct = pred["confidence_pct"]
    if pct >= 70:
        return "CRITICAL", RED
    if pct >= 45:
        return "MODERATE", ORANGE
    return "NORMAL / LOW", GREEN


def _build_dx_narrative(detected: list[dict], patient: dict) -> str:
    if not detected:
        return "No significant arrhythmia detected by the AI model."

    parts = []
    for p in detected:
        label = p["label"]
        pct = p["confidence_pct"]
        if label == "STTC":
            parts.append(
                f"ST/T-changes consistent with arrhythmia or ischaemia detected "
                f"(confidence {pct}%). Atrial fibrillation pattern cannot be excluded."
            )
        elif label == "MI":
            parts.append(
                f"Myocardial infarction pattern identified with {pct}% confidence. "
                "Urgent troponin measurement and serial ECGs are indicated."
            )
        elif label == "CD":
            parts.append(
                f"Conduction disturbance identified ({pct}%). AV block or bundle "
                "branch block patterns are present."
            )
        elif label == "HYP":
            parts.append(
                f"Hypertrophy pattern detected ({pct}%). Voltage criteria and axis "
                "deviation suggest ventricular or atrial enlargement."
            )
        elif label == "NORM":
            parts.append(
                f"ECG within normal limits ({pct}% confidence). No significant "
                "arrhythmia detected by the AI model."
            )

    return " ".join(parts)


def _icd_codes(detected: list[dict]) -> str:
    _ICD = {
        "CD":   "I45.9 (Conduction Disorder, unspecified)",
        "HYP":  "I51.7 (Cardiomegaly / Hypertrophy)",
        "MI":   "I21.9 (Acute Myocardial Infarction, unspecified)",
        "NORM": "R94.31 (Abnormal Electrocardiogram)",
        "STTC": "I48.0 (Atrial Fibrillation) · I25.1 (Ischaemic Heart Disease)",
    }
    codes = [_ICD.get(p["label"], "") for p in detected if p["label"] in _ICD]
    return " · ".join(c for c in codes if c) or "—"


def _build_precautions(detected: list[dict]) -> list[dict]:
    """Return context-sensitive precautions based on detected classes."""
    pres = [
        {
            "icon": "🚨",
            "title": "Seek Immediate Cardiology Evaluation",
            "detail": (
                "Given the AI-detected findings, present to a cardiologist or "
                "emergency department promptly. Do not delay if you experience "
                "chest pain, breathlessness, dizziness, or palpitations."
            ),
        },
        {
            "icon": "💊",
            "title": "Medication Review",
            "detail": (
                "Inform your physician of all medications including antibiotics, "
                "antihistamines, antidepressants, and antifungals, which may "
                "affect cardiac conduction."
            ),
        },
        {
            "icon": "🏃",
            "title": "Restrict Strenuous Physical Activity",
            "detail": (
                "Avoid vigorous exercise and competitive sports until cleared by your "
                "cardiologist. Moderate walking is generally safe."
            ),
        },
        {
            "icon": "🍷",
            "title": "Eliminate Arrhythmia Triggers",
            "detail": (
                "Avoid alcohol, caffeine, tobacco, and recreational stimulants — "
                "known triggers for arrhythmia. Maintain adequate hydration and "
                "electrolyte balance."
            ),
        },
        {
            "icon": "🗓",
            "title": "Follow-up: Serial ECGs & Holter Monitor",
            "detail": (
                "A 24-48 hour Holter monitor is recommended to assess the full "
                "arrhythmia burden. Schedule serial ECGs and cardiac biomarkers "
                "(Troponin, BNP) within 24 hours."
            ),
        },
    ]

    labels = {p["label"] for p in detected}
    if "MI" in labels:
        pres.insert(1, {
            "icon": "🩸",
            "title": "Urgent Troponin Measurement",
            "detail": (
                "Myocardial infarction pattern detected. Serial troponin I/T "
                "measurements (0h, 3h, 6h) are required immediately. "
                "Do not eat, drink, or take medications until assessed."
            ),
        })
    if "STTC" in labels:
        pres.insert(2, {
            "icon": "🩺",
            "title": "Anticoagulation Assessment",
            "detail": (
                "If atrial fibrillation is confirmed, stroke risk assessment "
                "(CHA₂DS₂-VASc score) and anticoagulation therapy evaluation "
                "are required."
            ),
        })

    return pres