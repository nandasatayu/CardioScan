/**
 * frontend/static/js/api.js
 * Thin API client — connects the HTML frontend to the FastAPI backend.
 *
 * Usage on the upload page:
 *   const result = await CardioAPI.analyse(fileInput.files[0], patientData);
 *   sessionStorage.setItem('analysis', JSON.stringify(result));
 *   window.location.href = '/report';
 *
 * Usage on the report page:
 *   const result = JSON.parse(sessionStorage.getItem('analysis'));
 *   CardioAPI.renderReport(result);
 */

const CardioAPI = (() => {
  const BASE = '';  // same origin — FastAPI serves both API and HTML

  /**
   * POST /api/analyse
   * @param {File}   file       — ECG file object from <input type="file">
   * @param {Object} patient    — PatientInfo fields
   * @param {Function} onProgress — optional progress callback (0–100)
   * @returns {Promise<Object>} AnalysisResponse JSON
   */
  async function analyse(file, patient = {}, onProgress = null) {
    const form = new FormData();
    form.append('file', file);
    form.append('patient', JSON.stringify(patient));

    // Use XMLHttpRequest for upload progress tracking
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();

      xhr.open('POST', `${BASE}/api/analyse`);

      xhr.upload.addEventListener('progress', (e) => {
        if (e.lengthComputable && onProgress) {
          onProgress(Math.round((e.loaded / e.total) * 40)); // 0-40%
        }
      });

      xhr.addEventListener('load', () => {
        if (xhr.status >= 200 && xhr.status < 300) {
          try {
            resolve(JSON.parse(xhr.responseText));
          } catch {
            reject(new Error('Invalid JSON response from server.'));
          }
        } else {
          let msg = `Server error ${xhr.status}`;
          try {
            const err = JSON.parse(xhr.responseText);
            msg = err.detail || err.message || msg;
          } catch {}
          reject(new Error(msg));
        }
      });

      xhr.addEventListener('error', () => reject(new Error('Network error.')));
      xhr.addEventListener('timeout', () => reject(new Error('Request timed out.')));

      xhr.timeout = 120_000; // 2 minutes
      xhr.send(form);
    });
  }

  /**
   * GET /health — check backend + model status
   */
  async function health() {
    const res = await fetch(`${BASE}/health`);
    return res.json();
  }

  /**
   * Get the PDF download URL for a report.
   */
  function pdfUrl(reportId) {
    return `${BASE}/api/report/${reportId}`;
  }

  /**
   * Populate the report.html page from an AnalysisResponse object.
   * Called on DOMContentLoaded on the report page.
   */
  function renderReport(data) {
    if (!data) return;

    // ── Patient band ────────────────────────────────────────────────
    const fullName = `${data.patient.firstName} ${data.patient.lastName}`.trim();
    _setText('pt-name', fullName || '—');
    _setText('pt-age-sex', `${data.patient.age} / ${capitalize(data.patient.sex)}`);
    _setText('pt-id', data.patient.pid || data.report_id);
    _setText('pt-doc', data.patient.doc || '—');

    // ── Report metadata ─────────────────────────────────────────────
    _setText('stamp-id', data.report_id);
    const dt = new Date(data.timestamp);
    _setText('stamp-date', `Date: ${dt.toLocaleDateString('en-IN', {
      day: '2-digit', month: 'long', year: 'numeric'
    })}`);
    _setText('gen-time', dt.toLocaleString('en-IN'));

    // ── Risk gauge ──────────────────────────────────────────────────
    const riskPct = Math.round(data.risk_pct);
    _setText('gauge-pct', riskPct);

    const circle = document.getElementById('gauge-circle');
    if (circle) {
      const r = 40;
      const circumference = 2 * Math.PI * r;
      const filled = (riskPct / 100) * circumference;
      const colour = data.risk_level === 'HIGH' ? '#e63946'
                   : data.risk_level === 'MODERATE' ? '#f4a261'
                   : '#2ec27e';
      circle.setAttribute('stroke', colour);
      setTimeout(() => {
        circle.style.strokeDasharray = `${filled} ${circumference - filled}`;
      }, 300);
      const pctEl = document.getElementById('gauge-pct');
      if (pctEl) pctEl.style.color = colour;
    }

    // ── Risk badge ──────────────────────────────────────────────────
    const badge = document.getElementById('risk-level-badge');
    if (badge) {
      badge.textContent = `${data.risk_level} RISK`;
      badge.className = 'risk-level ' + {
        HIGH: 'risk-high', MODERATE: 'risk-mod', LOW: 'risk-low',
      }[data.risk_level];
    }

    _setText('risk-desc', _riskDescription(data.risk_level, data.top_finding));

    // ── AI Confidence bars ──────────────────────────────────────────
    const barsContainer = document.getElementById('confidence-bars');
    if (barsContainer && data.predictions) {
      barsContainer.innerHTML = '';
      data.predictions.slice(0, 5).forEach(p => {
        const colour = p.confidence_pct > 60 ? 'var(--red)'
                     : p.confidence_pct > 40 ? 'var(--orange)'
                     : 'var(--teal)';
        barsContainer.innerHTML += `
          <div>
            <div style="display:flex;justify-content:space-between;font-size:0.8rem;margin-bottom:0.3rem;">
              <span style="color:var(--muted)">${p.label_full}</span>
              <span style="color:${colour};font-weight:600;">${p.confidence_pct}%</span>
            </div>
            <div style="height:5px;background:rgba(255,255,255,0.07);border-radius:100px;overflow:hidden">
              <div style="height:100%;width:${p.confidence_pct}%;background:${colour};border-radius:100px;transition:width 1s ease;"></div>
            </div>
          </div>
        `;
      });
    }

    // ── PDF download link ───────────────────────────────────────────
    if (data.pdf_url) {
      const dlBtn = document.getElementById('pdf-download-btn');
      if (dlBtn) {
        dlBtn.href = data.pdf_url;
        dlBtn.style.display = 'inline-flex';
      }
    }

    // ── Diagnosis box ───────────────────────────────────────────────
    const dxEl = document.getElementById('dx-text');
    if (dxEl) dxEl.textContent = data.top_finding;

    // ── Findings list ───────────────────────────────────────────────
    const findingsEl = document.getElementById('findings-list');
    if (findingsEl && data.predictions) {
      findingsEl.innerHTML = '';
      data.predictions.forEach(p => {
        const sevClass = p.confidence_pct > 60 ? 'critical'
                       : p.confidence_pct > 40 ? 'moderate' : 'normal';
        const sevLabel = p.confidence_pct > 60 ? 'Critical'
                       : p.confidence_pct > 40 ? 'Moderate' : 'Normal';
        findingsEl.innerHTML += `
          <div class="finding-card ${sevClass}">
            <div class="finding-severity">
              <span class="sev-badge sev-${sevClass}">${sevLabel}</span>
            </div>
            <div class="finding-content">
              <div class="finding-name">${p.label_full} (${p.label})</div>
              <div class="finding-detail">
                Probability: <strong>${p.confidence_pct}%</strong> &nbsp;·&nbsp;
                Epistemic uncertainty: <strong>±${p.uncertainty_pct}%</strong>
                ${p.predicted ? ' &nbsp;·&nbsp; <strong style="color:var(--red)">⚠ Detected</strong>' : ''}
              </div>
            </div>
          </div>
        `;
      });
    }
  }

  // ── Internal helpers ──────────────────────────────────────────────
  function _setText(id, text) {
    const el = document.getElementById(id);
    if (el) el.textContent = text ?? '—';
  }

  function capitalize(str) {
    if (!str) return '—';
    return str.charAt(0).toUpperCase() + str.slice(1);
  }

  function _riskDescription(level, finding) {
    if (level === 'HIGH')
      return `Significant findings detected (${finding}). Immediate cardiology consultation recommended.`;
    if (level === 'MODERATE')
      return `Moderate cardiac irregularities detected. Please consult your physician soon.`;
    return `No significant arrhythmia detected. Continue routine monitoring.`;
  }

  return { analyse, health, pdfUrl, renderReport };
})();