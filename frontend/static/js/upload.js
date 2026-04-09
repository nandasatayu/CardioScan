/**
 * frontend/static/js/upload.js
 * Wires the upload form to CardioAPI.analyse() and drives the progress UI.
 *
 * Include AFTER api.js:
 *   <script src="/static/js/api.js"></script>
 *   <script src="/static/js/upload.js"></script>
 */

document.addEventListener('DOMContentLoaded', () => {
  const dropZone   = document.getElementById('drop-zone');
  const fileInput  = document.getElementById('file-input');
  const filePreview = document.getElementById('file-preview');
  const fileNameEl = document.getElementById('file-name');
  const fileSizeEl = document.getElementById('file-size');
  const fileRemove = document.getElementById('file-remove');
  const submitBtn  = document.getElementById('submit-btn');
  const previewImg = document.getElementById('preview-img');
  const progressContainer = document.getElementById('progress-container');
  const progressFill = document.getElementById('progress-fill');
  const steps = [
    document.getElementById('ps1'),
    document.getElementById('ps2'),
    document.getElementById('ps3'),
    document.getElementById('ps4'),
  ].filter(Boolean);

  let selectedFile = null;

  // ── File selection ──────────────────────────────────────────────

  function handleFile(file) {
    selectedFile = file;
    fileNameEl.textContent = file.name;
    fileSizeEl.textContent = formatBytes(file.size);
    filePreview.classList.add('show');
    submitBtn.disabled = false;

    if (file.type.startsWith('image/')) {
      const reader = new FileReader();
      reader.onload = e => {
        previewImg.src = e.target.result;
        previewImg.style.display = 'block';
      };
      reader.readAsDataURL(file);
    } else {
      previewImg.style.display = 'none';
    }
  }

  fileInput.addEventListener('change', e => {
    if (e.target.files[0]) handleFile(e.target.files[0]);
  });

  dropZone.addEventListener('dragover', e => {
    e.preventDefault();
    dropZone.classList.add('drag-over');
  });
  dropZone.addEventListener('dragleave', () => dropZone.classList.remove('drag-over'));
  dropZone.addEventListener('drop', e => {
    e.preventDefault();
    dropZone.classList.remove('drag-over');
    if (e.dataTransfer.files[0]) handleFile(e.dataTransfer.files[0]);
  });

  fileRemove.addEventListener('click', () => {
    selectedFile = null;
    filePreview.classList.remove('show');
    previewImg.style.display = 'none';
    previewImg.src = '';
    fileInput.value = '';
    submitBtn.disabled = true;
  });

  // ── Form submission ─────────────────────────────────────────────

  submitBtn.addEventListener('click', async () => {
    if (!selectedFile) return;

    const patient = collectPatient();

    // Disable UI
    submitBtn.disabled = true;
    submitBtn.textContent = 'Analysing…';
    dropZone.style.pointerEvents = 'none';

    progressContainer.classList.add('show');
    setStep(0, 'active');
    setProgress(5);

    try {
      // Call the real backend
      const result = await CardioAPI.analyse(
        selectedFile,
        patient,
        (uploadPct) => {
          // 0-40% = upload phase
          setProgress(uploadPct);
          if (uploadPct > 10) setStep(0, 'done'), setStep(1, 'active');
        }
      );

      // Simulate remaining steps for UX
      await delay(600);
      setProgress(65);
      setStep(1, 'done');
      setStep(2, 'active');

      await delay(800);
      setProgress(85);
      setStep(2, 'done');
      setStep(3, 'active');

      await delay(500);
      setProgress(100);
      setStep(3, 'done');

      // Store result and navigate
      sessionStorage.setItem('analysis', JSON.stringify(result));
      await delay(400);
      window.location.href = '/report';

    } catch (err) {
      console.error(err);
      progressContainer.classList.remove('show');
      submitBtn.disabled = false;
      submitBtn.textContent = 'Analyse ECG';
      dropZone.style.pointerEvents = '';
      showError(err.message || 'Analysis failed. Please try again.');
    }
  });

  // ── Helpers ─────────────────────────────────────────────────────

  function collectPatient() {
    return {
      firstName: val('fname'),
      lastName:  val('lname'),
      age:       val('age') || '—',
      sex:       val('sex') || '—',
      pid:       val('pid'),
      doc:       val('doc') || '—',
      conditions: val('conditions') || 'None reported',
    };
  }

  function val(id) {
    const el = document.getElementById(id);
    return el ? el.value.trim() : '';
  }

  function setStep(idx, state) {
    if (!steps[idx]) return;
    steps[idx].className = `progress-step ${state}`;
    const icon = steps[idx].querySelector('.step-icon-sm');
    if (!icon) return;
    if (state === 'done')   icon.textContent = '✓';
    if (state === 'active') icon.textContent = '⟳';
    if (state === '')       icon.textContent = '—';
  }

  function setProgress(pct) {
    if (progressFill) progressFill.style.width = pct + '%';
  }

  function delay(ms) {
    return new Promise(r => setTimeout(r, ms));
  }

  function formatBytes(bytes) {
    if (bytes < 1024) return bytes + ' B';
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
    return (bytes / (1024 * 1024)).toFixed(1) + ' MB';
  }

  function showError(msg) {
    // Simple toast error — the HTML pages can style #error-toast
    const existing = document.getElementById('error-toast');
    if (existing) existing.remove();
    const toast = document.createElement('div');
    toast.id = 'error-toast';
    toast.style.cssText = `
      position:fixed;bottom:2rem;left:50%;transform:translateX(-50%);
      background:#e63946;color:#fff;padding:0.8rem 1.6rem;
      border-radius:10px;font-size:0.9rem;z-index:9999;
      box-shadow:0 8px 24px rgba(0,0,0,0.3);
    `;
    toast.textContent = `⚠ ${msg}`;
    document.body.appendChild(toast);
    setTimeout(() => toast.remove(), 6000);
  }
});