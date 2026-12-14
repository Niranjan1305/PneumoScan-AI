import { PredictionResponse } from '../types/api';

const ZONE_ORDER = [
  'Right Upper',
  'Left Upper',
  'Right Mid',
  'Left Mid',
  'Right Lower',
  'Left Lower',
];

const escapeHtml = (unsafe: string): string =>
  unsafe
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');

export const printClinicalSummary = (prediction: PredictionResponse, filename: string) => {
  const calProb = ((prediction.calibrated_probability ?? prediction.probability_mean) * 100).toFixed(1);
  const rawProb = ((prediction.raw_probability ?? prediction.probability_mean) * 100).toFixed(1);
  const tierLabel =
    prediction.tier === 'ELEVATED_SCORE'
      ? 'Elevated Score'
      : prediction.tier === 'BORDERLINE'
      ? 'Borderline Indeterminate'
      : 'Low Score';

  const zoneRows = ZONE_ORDER.map((z) => {
    const pct = ((prediction.zone_activations?.[z] ?? 0) * 100).toFixed(1);
    return `<tr><td>${escapeHtml(z)}</td><td style="font-family:monospace">${pct}%</td></tr>`;
  }).join('');

  const dicomRows = prediction.dicom_metadata
    ? `<p><strong>Anonymized DICOM:</strong> Modality=${escapeHtml(prediction.dicom_metadata.modality || 'N/A')}, View=${escapeHtml(prediction.dicom_metadata.view_position || 'N/A')}, Age=${escapeHtml(prediction.dicom_metadata.patient_age_raw || 'Unknown')}, Sex=${escapeHtml(prediction.dicom_metadata.patient_sex || 'N/A')} (PHI Stripped)</p>`
    : '';

  const html = `<!doctype html>
<html>
<head>
<meta charset="utf-8" />
<title>PneumoScan AI Triage Report - ${escapeHtml(filename)}</title>
<style>
  body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 28px; color: #0f172a; line-height: 1.45; }
  .banner { border: 1.5px solid #dc2626; background: #fef2f2; color: #991b1b; padding: 10px 14px; font-weight: 700; margin-bottom: 18px; border-radius: 6px; }
  h1 { font-size: 20px; margin: 0 0 6px 0; }
  .meta { color: #475569; font-size: 13px; margin-bottom: 16px; }
  .grid { display: flex; gap: 20px; margin-bottom: 18px; }
  .card { flex: 1; border: 1px solid #cbd5e1; border-radius: 6px; padding: 12px 14px; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 6px; }
  td, th { border-bottom: 1px solid #e2e8f0; padding: 5px 8px; text-align: left; }
  .images { display: flex; gap: 14px; margin: 16px 0; }
  .images img { width: 220px; height: 220px; object-fit: contain; border: 1px solid #cbd5e1; border-radius: 4px; background: #000; }
  .footer { margin-top: 22px; font-size: 12px; color: #334155; border-top: 1px solid #cbd5e1; padding-top: 10px; font-weight: 600; }
</style>
</head>
<body>
  <div class="banner">CLINICAL SCREENING SUMMARY — Model output, requires radiologist review.</div>
  <h1>PneumoScan AI Chest Radiograph Triage Report</h1>
  <div class="meta">Scan: <strong>${escapeHtml(filename)}</strong> &bull; Scan ID: ${escapeHtml(prediction.scan_id || 'N/A')} &bull; Generated: ${new Date().toISOString()}</div>
  <div class="grid">
    <div class="card">
      <div><strong>Model &amp; Runtime:</strong> ${escapeHtml(prediction.display_name || prediction.model_id)} (${escapeHtml(prediction.runtime_used || 'pytorch_fp32')}, ${prediction.inference_latency_ms ?? 'N/A'} ms)</div>
      <div><strong>Cohort Routing:</strong> ${escapeHtml(prediction.cohort_used)} (${escapeHtml(prediction.cohort_routing_source)})</div>
      <div><strong>Triage Tier:</strong> ${escapeHtml(tierLabel)} (${escapeHtml(prediction.predicted_label)})</div>
      <div><strong>Calibrated Score:</strong> ${calProb}% &plusmn; ${(prediction.uncertainty_std * 100).toFixed(2)}% (95% CI [${(prediction.ci_95_approx[0] * 100).toFixed(1)}%, ${(prediction.ci_95_approx[1] * 100).toFixed(1)}%])</div>
      <div><strong>Raw Probability:</strong> ${rawProb}% (Temperature T=${(prediction.temperature_applied ?? 1.0).toFixed(4)})</div>
      <div><strong>Confidence Tier:</strong> ${escapeHtml(prediction.confidence_tier)}</div>
      ${dicomRows}
    </div>
    <div class="card">
      <strong>6-Zone Grad-CAM++ Localization (Peak: ${escapeHtml(prediction.dominant_zone)})</strong>
      <table>${zoneRows}</table>
    </div>
  </div>
  <div class="card">
    <strong>Structured Preliminary Screening Note:</strong>
    <p>${escapeHtml(prediction.screening_note || prediction.recommendation)}</p>
  </div>
  <div class="images">
    <div><div style="font-size:12px;font-weight:600;margin-bottom:4px;">Preprocessed Input</div><img src="data:image/png;base64,${prediction.original_image_base64}" /></div>
    <div><div style="font-size:12px;font-weight:600;margin-bottom:4px;">Grad-CAM++ Overlay</div><img src="data:image/png;base64,${prediction.overlay_image_base64}" /></div>
  </div>
  <div class="footer">Model output, requires radiologist review. Screening aid only; does not confirm or exclude pathology.</div>
</body>
</html>`;

  const w = window.open('', '_blank', 'width=900,height=780');
  if (w) {
    w.document.open();
    w.document.write(html);
    w.document.close();
    w.focus();
    setTimeout(() => w.print(), 250);
  } else {
    const blob = new Blob([html], { type: 'text/html;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `clinical_triage_summary_${filename}.html`;
    a.click();
    URL.revokeObjectURL(url);
  }
};
