const $ = id => document.getElementById(id);
let entries = [], generation = 0, polling = null, reportStamp = null, modelSignature = null;
let requestPending = false, apiAvailable = false;
let resizeTruth = false;
function el(tag, text, cls) { const node = document.createElement(tag); if(text != null) node.textContent = text; if(cls) node.className = cls; return node; }
async function api(url, options) {
  const r = await fetch(url, options), data = await r.json();
  if (!r.ok) {
    if (r.status === 404 && url === '/api/evaluate-image') throw new Error('The backend is running an older version without Evaluation Mode. Please restart the backend and reload the page.');
    throw new Error(typeof data.detail === 'string' ? data.detail : `Invalid request (${r.status})`);
  }
  if (url === '/api/evaluation' && !options) $('stale-warning').hidden = !data.report?.stale;
  return data;
}
const imageSizes = new WeakMap();
function imageSize(file, label) {
  if (!imageSizes.has(file)) imageSizes.set(file, (async () => {
    if (file.size > 10 * 1024 * 1024) throw new Error(`${label}: maximum file size is 10 MB.`);
    if (file.type && !['image/jpeg', 'image/png'].includes(file.type)) throw new Error(`${label}: only JPEG and PNG are supported.`);
    let bitmap;
    try { bitmap = await createImageBitmap(file, {imageOrientation: 'none'}); }
    catch { throw new Error(`${label}: empty, corrupted, or invalid image file.`); }
    try {
      if (bitmap.width * bitmap.height > 16_000_000) throw new Error(`${label}: maximum image size is 16 megapixels.`);
      return {width: bitmap.width, height: bitmap.height};
    } finally { bitmap.close(); }
  })());
  return imageSizes.get(file);
}
async function validateUploads(file, truth, allowResize = resizeTruth) {
  const image = await imageSize(file, 'Endoscopy image');
  const gold = truth ? await imageSize(truth, 'Ground Truth') : null;
  const description = `Endoscopy image: ${image.width} × ${image.height} px` + (gold ? ` · Ground Truth: ${gold.width} × ${gold.height} px` : '');
  if (gold && (gold.width !== image.width || gold.height !== image.height)) {
    if (allowResize) return `${description}. Mask will be aligned to ${image.width} × ${image.height} px via nearest-neighbor before computing Dice/IoU.`;
    const error = new Error(`${description}. Resolution mismatch. Click “Align mask to image size” if the mask belongs to this image, or select another mask.`);
    error.dimensionMismatch = true;
    throw error;
  }
  return description + (gold ? ' · Dimensions match.' : '.');
}
async function showUploadStatus() {
  const token = generation, file = $('image-file').files[0], truth = $('truth-file').files[0];
  $('resize-tools').hidden = true;
  $('resize-truth').hidden = resizeTruth;
  $('reset-resize').hidden = !resizeTruth;
  if (!file) { $('upload-status').textContent = ''; return; }
  $('upload-status').className = 'note';
  $('upload-status').textContent = 'Checking image and dimensions…';
  try {
    const description = await validateUploads(file, truth);
    if (token === generation) {
      $('upload-status').textContent = description;
      $('resize-tools').hidden = !resizeTruth;
    }
  } catch (error) {
    if (token === generation) {
      $('upload-status').textContent = error.message;
      $('upload-status').className = error.dimensionMismatch ? 'note' : 'note error';
      $('resize-tools').hidden = !error.dimensionMismatch;
    }
  }
}
const fmt = n => n == null ? '—' : Number(n).toFixed(4);
function table(headers, rows) { const wrap=el('div',null,'table-wrap'), t=el('table'), head=el('tr'); headers.forEach(x=>head.append(el('th',x))); const thead=el('thead');thead.append(head);t.append(thead);const body=el('tbody');rows.forEach(row=>{const tr=el('tr');row.forEach(value=>{const td=el('td');td.append(value instanceof Node ? value : document.createTextNode(String(value)));tr.append(td)});body.append(tr)});t.append(body);wrap.append(t);return wrap; }
const integer = n => n == null ? '—' : Number(n).toLocaleString('en-US');
function architecture(r) {
  const name = {unet: 'U-Net', unetplusplus: 'U-Net++'}[r.architecture] || r.architecture || '—';
  return name + (r.encoder ? ' + ' + (r.encoder === 'resnet34' ? 'ResNet34' : r.encoder) : '');
}
function zoomImage(title, src) {
  $('zoom-title').textContent = title;
  $('zoom-image').src = src;
  $('zoom-image').alt = title;
  $('zoom-level').value = '100';
  $('zoom-image').style.width = '100%';
  $('image-dialog').showModal();
}
$('close-zoom').onclick = () => $('image-dialog').close();
$('zoom-level').oninput = () => { $('zoom-image').style.width = $('zoom-level').value + '%'; };
function card(title, data) {
  const f = el('figure', null, 'image-card'), img = el('img'), cap = el('figcaption'), link = el('a', 'Download PNG ↓');
  const view = el('button', null, 'image-view');
  img.src = 'data:image/png;base64,' + data;
  img.alt = title;
  view.type = 'button';
  view.setAttribute('aria-label', 'Zoom ' + title);
  view.onclick = () => zoomImage(title, img.src);
  view.append(img, el('span', '⤢ Zoom', 'zoom-hint'));
  link.href = img.src; link.download = title + '.png';
  cap.append(el('span', title), link);
  f.append(view, cap);
  return f;
}
function beforeAfter(original, r, hasGroundTruth = false) {
  const box = el('figure', null, 'before-after image-card');
  const stage = el('div', null, 'before-after-stage'), base = el('img'), overlay = el('img', null, 'overlay-layer');
  const overlayPrefix = hasGroundTruth ? 'Mask Overlay — ' : 'Overlay — ';
  base.src = 'data:image/png;base64,' + original; base.alt = 'Original — ' + r.name;
  overlay.src = 'data:image/png;base64,' + r.overlay; overlay.alt = overlayPrefix + r.name;
  overlay.style.clipPath = 'inset(0 0 0 50%)';
  const divider = el('span', null, 'comparison-divider'); divider.style.left = '50%';
  const leftLabel = el('span', 'Original', 'before-label'), rightLabel = el('span', hasGroundTruth ? 'Mask Overlay' : 'Overlay', 'after-label');
  stage.append(base, overlay, divider, leftLabel, rightLabel);
  const controls = el('figcaption', null, 'viewer-controls'), sliderLabel = el('label', 'Before / After'), slider = el('input');
  slider.type = 'range'; slider.min = '0'; slider.max = '100'; slider.value = '50';
  slider.setAttribute('aria-label', 'Before / After position — ' + r.name);
  slider.oninput = () => {
    overlay.style.clipPath = `inset(0 0 0 ${slider.value}%)`;
    divider.style.left = slider.value + '%';
  };
  sliderLabel.append(slider);
  const toggleLabel = el('label', null, 'overlay-toggle'), toggle = el('input');
  toggle.type = 'checkbox'; toggle.checked = true;
  toggle.onchange = () => { overlay.hidden = !toggle.checked; divider.hidden = !toggle.checked; rightLabel.hidden = !toggle.checked; slider.disabled = !toggle.checked; };
  toggleLabel.append(toggle, document.createTextNode('Show overlay'));
  const zoom = el('button', '⤢ Zoom overlay'); zoom.type = 'button';
  zoom.onclick = () => zoomImage(overlayPrefix + r.name, toggle.checked ? overlay.src : base.src);
  controls.append(sliderLabel, toggleLabel, zoom);
  box.append(stage, controls);
  return box;
}
function stat(label, value) {
  const box = el('div', null, 'stat'); box.append(el('span', label), el('strong', value)); return box;
}
function resolveSeverity(r) {
  if (r.severity) return r.severity;
  const pct = Number(r.foreground_percent || 0);
  if (r.empty_mask || pct <= 0) {
    return {
      level: 'none', binary_level: 'none', label: 'No polyp detected', binary_label: 'Not detected',
      badge: 'NOT DETECTED', score: 0, area_percent: 0, diameter_percent: 0,
      border_irregularity: 0, lesion_count: 0, mean_confidence: null,
      reasons: ['No pixels exceeded the 0.5 segmentation threshold'],
      recommendation: 'No suspected polyp region was detected in this frame.'
    };
  }
  const score = Math.min(100, Math.round((pct / 28) * 1000) / 10);
  const binary_level = score >= 50 ? 'severe' : 'mild';
  const binary_label = binary_level === 'severe' ? 'Severe' : 'Mild';
  const level = score < 40 ? 'mild' : score < 65 ? 'moderate' : 'severe';
  const label = level === 'mild' ? 'Mild severity' : level === 'moderate' ? `Moderate severity (${binary_label})` : 'Severe condition';
  const badge = level === 'mild' ? 'MILD · LOW RISK' : level === 'moderate' ? 'MODERATE · FOLLOW-UP' : 'SEVERE · HIGH RISK';
  return {
    level, binary_level, label, binary_label, badge, score, area_percent: pct,
    diameter_percent: null, border_irregularity: null, lesion_count: 1, mean_confidence: null,
    reasons: [`Predicted polyp covers ${pct}% of the frame`],
    recommendation: binary_level === 'severe'
      ? 'Large lesion area (Assessment: Severe). Prioritize specialist review and histopathological biopsy.'
      : 'Small lesion area (Assessment: Mild). Routine follow-up or endoscopic resection per clinical guidance.'
  };
}
function severityPanel(r, hasGroundTruth = false) {
  const sev = resolveSeverity(r);
  const box = el('section', null, `severity-card severity-${sev.level}`);
  const header = el('div', null, 'severity-header');
  const titleWrap = el('div');
  titleWrap.append(
    el('span', hasGroundTruth ? 'DISEASE SEVERITY ASSESSMENT (FROM GROUND TRUTH MASK)' : 'DISEASE SEVERITY PREDICTION (MILD / SEVERE)', 'severity-eyebrow'),
    el('h4', `${sev.binary_level === 'none' ? 'No polyp detected' : 'Assessment: ' + sev.binary_label} · ${sev.label}`)
  );
  header.append(titleWrap, el('span', sev.badge, `severity-badge severity-badge-${sev.level}`));
  box.append(header);

  const meterWrap = el('div', null, 'severity-meter-wrap');
  const meterBar = el('div', null, 'severity-meter');
  const meterFill = el('div', null, `severity-meter-fill severity-fill-${sev.level}`);
  meterFill.style.width = `${Math.min(100, Math.max(0, sev.score || 0))}%`;
  meterBar.append(meterFill);
  meterWrap.append(
    el('span', `Severity score: ${sev.score}/100`),
    meterBar
  );
  box.append(meterWrap);

  const chips = el('div', null, 'severity-chips');
  chips.append(el('span', `Area: ${sev.area_percent ?? r.foreground_percent ?? 0}%`));
  if (sev.diameter_percent != null) chips.append(el('span', `Diameter: ${sev.diameter_percent}%`));
  if (sev.border_irregularity != null) chips.append(el('span', `Border irregularity: ${sev.border_irregularity}`));
  if (sev.lesion_count != null) chips.append(el('span', `Lesions: ${sev.lesion_count}`));
  if (sev.mean_confidence != null && sev.level !== 'none') chips.append(el('span', `Confidence: ${(sev.mean_confidence * 100).toFixed(1)}%`));
  box.append(chips);

  if (Array.isArray(sev.reasons) && sev.reasons.length) {
    const list = el('ul', null, 'severity-reasons');
    sev.reasons.forEach(reason => list.append(el('li', reason)));
    box.append(list);
  }
  if (sev.recommendation) {
    box.append(el('p', sev.recommendation, 'severity-recommendation'));
  }
  return box;
}
function renderResults(target, data) {
  target.replaceChildren();
  target.className = '';
  const hasGroundTruth = Boolean(data.ground_truth);
  const source = el('div', null, 'image-grid source-grid');
  source.append(card('Original Image', data.original));
  if (hasGroundTruth) source.append(card(data.ground_truth_alignment?.resized ? 'Ground Truth · Resized' : 'Ground Truth Mask', data.ground_truth));
  target.append(source);
  if (data.ground_truth_alignment?.resized) {
    const a = data.ground_truth_alignment;
    target.append(el('p', `Ground Truth was resized from ${a.original_width} × ${a.original_height} to ${a.target_width} × ${a.target_height} px via nearest-neighbor. Dice/IoU below are computed against the aligned mask.`, 'notice'));
  }
  if (data.image_width) target.append(el('p', `Original dimensions: ${data.image_width} × ${data.image_height} px · Device: ${data.device?.toUpperCase() || '—'}`, 'note'));
  const comparison = el('div', null, data.results.length > 1 ? 'model-comparison' : 'single-result');
  data.results.forEach(r => {
    const maskFromTruth = hasGroundTruth || r.mask_source === 'ground_truth';
    const section = el('article', null, 'model-result'), head = el('div', null, 'model-heading');
    head.append(el('span', r.experiment || 'MODEL', 'badge'), el('h3', r.name), el('p', architecture(r), 'model-architecture'));
    const checkpoint = el('p', null, 'checkpoint'); checkpoint.append(document.createTextNode('Checkpoint / '), el('code', r.checkpoint || '—'));
    const sev = resolveSeverity(r);
    const stats = el('div', null, 'model-stats');
    stats.append(stat('Inference time', `${r.inference_ms} ms`), stat('Parameters', integer(r.parameter_count)),
      stat(maskFromTruth ? 'Mask area' : 'Predicted area', `${integer(r.foreground_pixels)} px · ${r.foreground_percent ?? '—'}%`),
      stat(maskFromTruth ? 'Mask severity' : 'Predicted severity', `${sev.binary_label} (${sev.score}/100)`));
    if (r.metrics) stats.append(stat('Dice ↑', fmt(r.metrics.dice)), stat('IoU ↑', fmt(r.metrics.iou)));
    section.append(head, checkpoint, severityPanel(r, maskFromTruth), stats);
    const grid = el('div', null, maskFromTruth ? 'image-grid prediction-grid single-card' : 'image-grid prediction-grid');
    if (!maskFromTruth && r.mask) grid.append(card('Prediction Mask — ' + r.name, r.mask));
    grid.append(card((maskFromTruth ? 'Mask Overlay — ' : 'Overlay — ') + r.name, r.overlay));
    section.append(grid, beforeAfter(data.original, r, maskFromTruth));
    section.append(el('p', `Processing ${r.processing_ms} ms · Threshold ${r.threshold ?? 0.5}`, 'note'));
    if (r.empty_mask) {
      section.append(el('p', maskFromTruth
        ? 'Empty Ground Truth Mask: no polyp foreground pixels were found in the uploaded mask.'
        : 'Empty mask: no pixels reached threshold 0.5. A ground truth mask is needed to determine whether lesions were missed.', 'notice'));
    }
    comparison.append(section);
  });
  target.append(comparison);
}
function metrics(results, alignment = null, hasGroundTruth = false) {
  const withTruth = Boolean(hasGroundTruth || alignment || results.some(r => r.metrics != null || r.mask_source === 'ground_truth'));
  const value = (r, key) => r.metrics ? fmt(r.metrics[key]) : 'Requires Ground Truth';
  const rows = [
    ['Architecture', ...results.map(architecture)],
    ['Checkpoint', ...results.map(r => r.checkpoint || '—')],
    ['Ground Truth', ...results.map(r => !r.metrics ? 'Not uploaded' : alignment?.resized ? 'Resized · nearest-neighbor' : 'Original size')],
    ...(withTruth ? [] : [['Prediction Mask', ...results.map(() => 'Displayed above')]]),
    ['Overlay', ...results.map(() => withTruth ? 'Ground Truth Mask · toggle · Before/After' : 'Prediction · toggle · Before/After')],
    ['Image Dice ↑', ...results.map(r => value(r, 'dice'))],
    ['Image IoU ↑', ...results.map(r => value(r, 'iou'))],
    [withTruth ? 'Mask area (pixels)' : 'Predicted area (pixels)', ...results.map(r => integer(r.foreground_pixels))],
    [withTruth ? 'Mask area (%)' : 'Predicted area (%)', ...results.map(r => r.foreground_percent == null ? '—' : r.foreground_percent + '%')],
    ['Disease severity (Mild / Severe)', ...results.map(r => { const s = resolveSeverity(r); return `${s.binary_label} · ${s.label}`; })],
    ['Severity score (0–100)', ...results.map(r => `${resolveSeverity(r).score}/100`)],
    ['Lesions / Border irregularity', ...results.map(r => { const s = resolveSeverity(r); return `${s.lesion_count ?? '—'} lesion(s) · border ${s.border_irregularity ?? '—'}`; })],
    ['Inference time (ms)', ...results.map(r => r.inference_ms)],
    ['Parameters', ...results.map(r => integer(r.parameter_count))],
    ['False positives (pixels)', ...results.map(r => integer(r.metrics?.false_positive_pixels))],
    ['False negatives (pixels)', ...results.map(r => integer(r.metrics?.false_negative_pixels))],
  ];
  const tbl = table(['Metric', ...results.map(r => r.name)], rows);
  const tbody = tbl.childNodes[0]?.childNodes[1];
  if (tbody) {
    tbody.childNodes.forEach(tr => {
      const label = tr.childNodes[0]?.textContent;
      if (label === 'Image Dice ↑' || label === 'Image IoU ↑') tr.className = 'metric-highlight';
    });
  }
  const box = el('section', null, 'comparison-metrics');
  box.append(el('h3', results.length > 1 ? 'Side-by-Side Image Comparison' : 'Image Metrics'), tbl);
  return box;
}
function activateTab(tab, reset = true) {
  $('analysis-workspace').hidden = tab === 'research';
  $('reports').hidden = tab !== 'evaluation';
  $('research').hidden = tab !== 'research';
  document.querySelectorAll('[data-tab]').forEach(button => {
    button.classList.toggle('active', button.dataset.tab === tab);
    button.setAttribute('aria-pressed', String(button.dataset.tab === tab));
  });
  if (tab === 'research') { loadHistory(); loadStudy(); return; }
  const modes = {segment: 'single', compare: 'compare', evaluation: 'evaluation'};
  const previous = $('prediction-mode').value;
  $('prediction-mode').value = modes[tab];
  if (isComparison() && $('model-a').value === $('model-b').value) {
    $('model-b').value = entries.find(e => e.available && e.id !== $('model-a').value)?.id || '';
  }
  if (reset && previous !== modes[tab]) invalidate();
  updateControls();
  if (tab === 'evaluation') poll();
}
document.querySelectorAll('[data-tab]').forEach(button => button.onclick = () => activateTab(button.dataset.tab));
function isEvaluation() { return $('prediction-mode').value === 'evaluation'; }
function isComparison() { return ['compare', 'evaluation'].includes($('prediction-mode').value); }
function updateControls() {
  const comparing = isComparison(), evaluating = isEvaluation();
  $('truth-file').required = evaluating;
  if (evaluating) $('truth-input').open = true;
  $('truth-summary').textContent = evaluating ? 'Ground Truth Mask · required' : 'Add Ground Truth Mask (optional)';
  $('mode-label').textContent = evaluating ? 'EVALUATION MODE' : comparing ? 'MODEL COMPARISON' : 'SEGMENTATION MODE';
  $('workspace-title').textContent = evaluating ? 'Evaluate with Ground Truth' : comparing ? 'U-Net E3 & U-Net++ E4' : 'Endoscopy Image Segmentation';
  $('second-model').hidden = !comparing;
  $('model-b').required = comparing;
  const a = entries.find(e => e.id === $('model-a').value);
  const b = entries.find(e => e.id === $('model-b').value);
  const ready = a?.available && (!comparing || (b?.available && a.id !== b.id));
  $('predict-button').disabled = requestPending || !apiAvailable || !ready || (evaluating && !$('truth-file').files[0]);
  $('predict-button').textContent = requestPending ? 'Processing…' : evaluating ? 'Evaluate Both Models ↗' : comparing ? 'Segment & Compare ↗' : 'Segment Polyp ↗';
}
function invalidate() {
  generation++;
  $('results').className = 'empty';
  $('results').replaceChildren(el('span', '⊞'), el('h3', 'No results yet'));
  $('metrics').replaceChildren();
  $('timing').textContent = 'NOT RUN';
  $('message').className = '';
  $('message').textContent = isComparison() && $('model-a').value === $('model-b').value
    ? 'Please select two different models to compare.'
    : '';
  updateControls();
  showUploadStatus();
}
$('clear-truth').onclick = () => { $('truth-file').value = ''; resizeTruth = false; invalidate(); };
$('resize-truth').onclick = () => { resizeTruth = true; invalidate(); };
$('reset-resize').onclick = () => { resizeTruth = false; invalidate(); };
['image-file', 'truth-file', 'model-a', 'model-b', 'prediction-mode'].forEach(id => {
  $(id).addEventListener('change', () => {
    if (id === 'image-file' || id === 'truth-file') resizeTruth = false;
    if (id === 'prediction-mode' && isComparison() && $('model-a').value === $('model-b').value) {
      $('model-b').value = entries.find(e => e.available && e.id !== $('model-a').value)?.id || '';
    }
    if (id === 'prediction-mode') activateTab(isEvaluation() ? 'evaluation' : isComparison() ? 'compare' : 'segment', false);
    invalidate();
  });
});
$('compare-form').onsubmit = async event => {
  event.preventDefault();
  if (requestPending) return;
  const token = ++generation, comparing = isComparison();
  const file = $('image-file').files[0], truth = $('truth-file').files[0], msg = $('message');
  if (!file) return;
  msg.className = '';
  if (isEvaluation() && !truth) {
    msg.textContent = 'Evaluation Mode requires a Ground Truth Mask matching the endoscopy image.'; msg.className = 'error'; return;
  }
  if ([file, truth].some(f => f && f.size > 10 * 1024 * 1024)) {
    msg.textContent = 'Maximum file size is 10 MB per file.'; msg.className = 'error'; return;
  }
  if (comparing && $('model-a').value === $('model-b').value) {
    msg.textContent = 'Please select two different models.'; msg.className = 'error'; return;
  }
  const form = new FormData();
  form.append('file', file);
  if (truth) form.append('ground_truth', truth);
  if (truth && resizeTruth) form.append('resize_ground_truth', 'true');
  if (comparing) {
    form.append('model_a', $('model-a').value);
    form.append('model_b', $('model-b').value);
  } else {
    form.append('model', $('model-a').value);
  }
  requestPending = true;
  updateControls();
  $('results').replaceChildren(el('p', 'Processing image…'));
  $('metrics').replaceChildren();
  $('timing').textContent = 'RUNNING';
  msg.textContent = comparing ? 'Running both models on the same image…' : 'Running the selected model…';
  try {
    const uploadDescription = await validateUploads(file, truth);
    if (token !== generation) return;
    $('upload-status').textContent = uploadDescription;
    $('upload-status').className = 'note';
    const data = await api(isEvaluation() ? '/api/evaluate-image' : comparing ? '/api/compare' : '/api/predict', {method: 'POST', body: form});
    if (token !== generation) return;
    renderResults($('results'), data);
    $('metrics').replaceChildren(metrics(data.results, data.ground_truth_alignment, Boolean(data.ground_truth)));
    $('timing').textContent = `TOTAL ${data.total_ms} ms`;
    msg.textContent = data.ground_truth_alignment?.resized ? 'Ground Truth aligned to image size · Dice/IoU computed.' : truth ? 'Dice/IoU computed.' : '';
  } catch (error) {
    if (token === generation) {
      if (error.dimensionMismatch) {
        $('upload-status').textContent = error.message;
        $('upload-status').className = 'note';
        $('resize-tools').hidden = false;
      }
      msg.textContent = error.message; msg.className = 'error'; $('timing').textContent = 'ERROR';
      $('results').replaceChildren(el('p', 'No new results. Check the error message and try again.'));
    }
  } finally {
    requestPending = false;
    updateControls();
  }
};
function chart(rows,keys,title){const box=el('div'),canvas=el('canvas');canvas.width=640;canvas.height=260;canvas.setAttribute('role','img');canvas.setAttribute('aria-label',title);box.append(el('h3',title),canvas);const c=canvas.getContext('2d'),colors=['#087c64','#c17a24'];let max=Math.max(1,...rows.flatMap(r=>keys.map(k=>r[k])));const x=i=>46+i*550/Math.max(1,rows.length-1),y=v=>210-v/max*170;c.fillStyle='#71847a';c.font='12px sans-serif';for(let i=0;i<=4;i++){const v=max*i/4;c.fillText(v.toFixed(2),4,y(v)+4);c.strokeStyle='#e6ede8';c.beginPath();c.moveTo(44,y(v));c.lineTo(610,y(v));c.stroke()}keys.forEach((key,k)=>{c.strokeStyle=colors[k];c.lineWidth=2;c.beginPath();rows.forEach((r,i)=>i?c.lineTo(x(i),y(r[key])):c.moveTo(x(i),y(r[key])));c.stroke();rows.forEach((r,i)=>{c.fillStyle=colors[k];c.beginPath();c.arc(x(i),y(r[key]),2,0,Math.PI*2);c.fill()});c.fillText(key,50+k*200,20)});c.fillStyle='#71847a';c.fillText('Epoch '+rows[0].epoch,45,240);c.fillText('Epoch '+rows.at(-1).epoch,530,240);return box;}
async function loadHistory(){try{const histories=await api('/api/history');$('histories').replaceChildren();histories.forEach(h=>{const box=el('article',null,'history');box.append(el('h3',h.name));if(!h.rows.length){box.append(el('p',h.error||'No training history available yet. Charts are never synthesized from placeholder data.'),el('code',h.path));}else{box.append(chart(h.rows,['train_loss','val_loss'],'Loss per Epoch'),chart(h.rows,['val_dice','val_iou'],'Validation Dice / IoU'));const detail=el('details');detail.append(el('summary','View per-epoch metrics'),table(['Epoch','Train loss','Val loss','Dice','IoU'],h.rows.map(r=>[r.epoch,fmt(r.train_loss),fmt(r.val_loss),fmt(r.val_dice),fmt(r.val_iou)])));box.append(detail)}$('histories').append(box)})}catch(e){$('histories').textContent=e.message}}
$('refresh-history').onclick=loadHistory;
async function showCase(id,index){$('case-results').textContent='Loading test case…';try{const d=await api(`/api/evaluation/case/${encodeURIComponent(id)}/${index}`);renderResults($('case-results'),d);$('case-results').append(metrics(d.results,d.ground_truth_alignment,Boolean(d.ground_truth)));$('case-results').scrollIntoView({behavior:'smooth',block:'start'})}catch(e){$('case-results').textContent=e.message}}
function report(data){if(!data){$('test-results').textContent='No report available yet.';return;}if(reportStamp===data.created_at)return;reportStamp=data.created_at;$('test-results').replaceChildren(el('p','Report generated: '+new Date(data.created_at).toLocaleString('en-US')),el('p',data.research_warning || 'Data independence and training provenance require verification.', 'notice'),table(['Model','Images','Mean Dice ↑','Mean IoU ↑','Avg Inference (ms)'],data.models.map(m=>[m.name,m.count,fmt(m.dice),fmt(m.iou),m.inference_ms.toFixed(2)])));$('failures').replaceChildren();data.models.forEach(m=>{const box=el('div');box.append(el('h3',m.name));box.append(table(['Test Image','Dice','IoU','FP','FN',''],m.samples.slice(0,5).map(s=>{const b=el('button','Inspect case ↗');b.onclick=()=>showCase(m.id,s.index);return[s.image.split(/[\\/]/).at(-1),fmt(s.dice),fmt(s.iou),s.false_positive_pixels,s.false_negative_pixels,b]})));$('failures').append(box)})}
async function poll(){clearTimeout(polling);try{const d=await api('/api/evaluation'),j=d.job;$('evaluate').disabled=j.status==='running';$('progress').hidden=j.status!=='running';$('progress').max=j.total||1;$('progress').value=j.completed;$('evaluation-status').textContent=j.status==='running'?`Evaluating ${j.completed}/${j.total} inferences…`:j.status==='error'?'Evaluation error: '+j.error:j.status==='complete'?'Evaluation complete.':'';report(d.report);if(j.status==='running')polling=setTimeout(poll,1800)}catch(e){$('evaluation-status').textContent=e.message;$('evaluate').disabled=false}}
$('evaluate').onclick=async()=>{$('evaluate').disabled=true;try{await api('/api/evaluation',{method:'POST'});poll()}catch(e){$('evaluation-status').textContent=e.message;$('evaluate').disabled=false}};
function renderTraining() {
  const target = $('training-status');
  target.replaceChildren();
  entries.filter(e => e.progress).forEach(entry => {
    const p = entry.progress;
    const text = p.state === 'complete' ? 'Completed per configuration' : p.state === 'checkpoint_available' ? 'Temporary checkpoint available · not complete' : 'No checkpoint available for inference';
    target.append(el('h3', entry.name), el('p', `${text} · Logged epochs: ${p.epochs}/${p.max_epochs} · Best validation Dice: ${fmt(p.best_val_dice)}`));
    const phases = {training: 'Training', resuming: 'Resuming from checkpoint', verifying: 'Verifying checkpoint', evaluating: 'Evaluating test set', complete: 'Training and evaluation complete', error: 'Training workflow error'};
    if (p.phase) target.append(el('p', `${phases[p.phase] || p.phase}${p.updated_at ? ' · updated ' + new Date(p.updated_at).toLocaleString('en-US') : ''}`));
    const bar = el('progress'); bar.max = p.max_epochs; bar.value = p.epochs; bar.setAttribute('aria-label', 'Logged epochs'); target.append(bar);
    if (p.error) target.append(el('p', p.error, 'error'));
  });
  if (!target.childNodes.length) target.textContent = 'No active training runs in configuration.';
}
async function refreshModels() {
  try {
    const data = await api('/api/models');
    entries = data.models.filter(entry => entry.evaluation_enabled !== false);
    apiAvailable = true;
    $('connection').textContent = `● API connected · ${data.device.toUpperCase()}`;
    const signature = JSON.stringify(entries);
    if (signature !== modelSignature) {
      ['a', 'b'].forEach((side, index) => {
        const select = $('model-' + side), previous = select.value;
        select.replaceChildren();
        entries.forEach(entry => {
          const suffix = !entry.available ? ' · awaiting checkpoint' : entry.progress && entry.progress.state !== 'complete' ? ' · preliminary' : '';
          const option = el('option', entry.name + suffix); option.value = entry.id; option.disabled = !entry.available; select.append(option);
        });
        const preferred = entries.find(e => e.id === previous && e.available) || entries.filter(e => e.available)[index];
        select.value = preferred?.id || '';
      });
      renderTraining();
      if (!$('research').hidden) loadHistory();
      modelSignature = signature;
    }
    updateControls();
  } catch (error) {
    apiAvailable = false;
    $('connection').textContent = 'API disconnected';
    $('training-status').textContent = error.message;
    updateControls();
  }
}
$('refresh-models').onclick = refreshModels;
setInterval(() => { if (!document.hidden) refreshModels(); }, 15000);
refreshModels();

async function loadStudy() {
  try {
    const data = await api('/api/study'), state = data.status;
    const labels = {not_started: 'Not started', training: 'Training', evaluating: 'Evaluating test set', complete: 'Complete', error: 'Study error'};
    $('study-status').textContent = `${labels[state.phase] || state.phase} · ${state.completed_runs || 0}/${state.total_runs || 6} runs` + (state.run ? ` · ${state.run}` : '') + (state.error ? ` · ${state.error}` : '');
    $('study-results').replaceChildren();
    if (data.summary) {
      const fixed = data.summary.models.fixed_0_5;
      $('study-results').append(table(['Model', 'Dice mean ± SD across seeds', 'IoU mean ± SD across seeds'], Object.entries(fixed).map(([name, metrics]) => [name, `${fmt(metrics.dice.mean)} ± ${fmt(metrics.dice.std_across_seeds)}`, `${fmt(metrics.iou.mean)} ± ${fmt(metrics.iou.std_across_seeds)}`])));
      $('study-results').append(el('p', 'Unified 0.5 threshold at original resolution. Statistical power is limited with few seeds; patient/video metadata is not yet verified.', 'note'));
    }
  } catch (error) { $('study-status').textContent = error.message; }
}
$('refresh-study').onclick = loadStudy;
