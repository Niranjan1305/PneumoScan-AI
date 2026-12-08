import React, { useEffect, useState } from 'react';
import {
  Alert,
  Box,
  Button,
  Card,
  CardContent,
  Chip,
  CircularProgress,
  Divider,
  FormControl,
  FormControlLabel,
  Grid,
  InputLabel,
  LinearProgress,
  MenuItem,
  Paper,
  Select,
  Stack,
  Switch,
  Table,
  TableBody,
  TableCell,
  TableContainer,
  TableHead,
  TableRow,
  TextField,
  ToggleButton,
  ToggleButtonGroup,
  Typography,
} from '@mui/material';
import CheckCircleIcon from '@mui/icons-material/CheckCircle';
import CloudUploadIcon from '@mui/icons-material/CloudUpload';
import PrintOutlinedIcon from '@mui/icons-material/PrintOutlined';
import QueueIcon from '@mui/icons-material/Queue';
import ScienceIcon from '@mui/icons-material/Science';
import ShieldOutlinedIcon from '@mui/icons-material/ShieldOutlined';
import ViewSidebarOutlinedIcon from '@mui/icons-material/ViewSidebarOutlined';
import WarningIcon from '@mui/icons-material/Warning';
import { DisclaimerBanner } from '../components/DisclaimerBanner';
import { ImageCompareSlider } from '../components/ImageCompareSlider';

interface DemoSample {
  demo_filename: string;
  ground_truth_class: string;
  subtype: string;
  patient_id: string;
}

interface RegisteredModel {
  model_id: string;
  architecture: string;
  display_name: string;
  cohort_scope: string;
  is_default: boolean;
  weights_available: boolean;
  onnx_available?: boolean;
  supported_runtimes?: string[];
  operating_cutoff: number;
  supports_cohort_routing: boolean;
}

interface DicomMetadata {
  patient_age_raw: string | null;
  patient_age_years: number | null;
  patient_sex: string | null;
  view_position: string | null;
  modality: string | null;
  photometric_interpretation: string;
  inferred_cohort: string | null;
  phi_stripped: boolean;
}

interface PredictionResponse {
  scan_id?: string;
  probability: number;
  calibrated_probability?: number;
  raw_probability?: number;
  temperature_applied?: number;
  runtime_used?: string;
  inference_latency_ms?: number;
  calibrated_t_low?: number;
  calibrated_t_high?: number;
  normal_probability: number;
  predicted_label: string;
  tier: string;
  badge: string;
  color: string;
  operating_threshold: number;
  t_low: number;
  t_high: number;
  is_single_cutoff: boolean;
  operating_band_display: string;
  recommendation: string;
  disclaimer: string;
  original_image_base64: string;
  overlay_image_base64: string;
  heatmap_base64: string;
  model_id: string;
  model_name: string;
  display_name: string;
  cohort_used: string;
  cohort_routing_source: string;
  probability_mean: number;
  uncertainty_std: number;
  ci_95_approx: [number, number];
  confidence_tier: string;
  tta_enabled: boolean;
  tta_view_probabilities: Record<string, number>;
  zone_activations: Record<string, number>;
  dominant_zone: string;
  screening_note: string;
  dicom_metadata: DicomMetadata | null;
}

interface FeedbackSummary {
  total_reviewed: number;
  confirmed_ai_count: number;
  false_positive_count: number;
  false_negative_count: number;
  uncertain_escalated_count: number;
  agreement_rate: number | null;
  agreement_rate_pct: number | null;
}

interface BatchItem extends PredictionResponse {
  filename: string;
  priority_bucket: number;
  triage_category: 'PNEUMONIA' | 'UNCERTAIN' | 'NORMAL';
  worklist_rank: number;
}

interface BatchResponse {
  model_id: string;
  cohort_requested: string;
  tta_enabled: boolean;
  count: number;
  summary: {
    pneumonia_count: number;
    uncertain_count: number;
    normal_count: number;
  };
  disclaimer: string;
  results: BatchItem[];
}

const ZONE_ORDER = [
  'Right Upper',
  'Left Upper',
  'Right Mid',
  'Left Mid',
  'Right Lower',
  'Left Lower',
];

const MAX_BATCH_SCANS = 20;

const getTierChipLabel = (tier: string): string => {
  if (tier === 'ELEVATED_SCORE') return 'Elevated Probability Score';
  if (tier === 'BORDERLINE') return 'Borderline Indeterminate Score';
  return 'Low Probability Score';
};

const getConfidenceChipStyle = (confidenceTier: string) => {
  if (confidenceTier.startsWith('High')) {
    return { bg: 'rgba(22, 163, 74, 0.12)', fg: '#15803d', border: 'rgba(22, 163, 74, 0.35)' };
  }
  if (confidenceTier.startsWith('Uncertain')) {
    return { bg: 'rgba(217, 119, 6, 0.14)', fg: '#b45309', border: 'rgba(217, 119, 6, 0.4)' };
  }
  return { bg: 'rgba(2, 132, 199, 0.12)', fg: '#0369a1', border: 'rgba(2, 132, 199, 0.35)' };
};

const getTriageCategoryChip = (category: BatchItem['triage_category']) => {
  if (category === 'PNEUMONIA') return { color: 'error' as const, label: 'PNEUMONIA (High Priority)' };
  if (category === 'UNCERTAIN') return { color: 'warning' as const, label: 'UNCERTAIN (Review)' };
  return { color: 'success' as const, label: 'NORMAL (Low Risk)' };
};

interface DiagnosticPanelProps {
  prediction: PredictionResponse;
  filename?: string;
  titlePrefix?: string;
  feedbackSummary?: FeedbackSummary | null;
  onFeedbackRecorded?: (summary: FeedbackSummary) => void;
}

const escapeHtml = (unsafe: string): string =>
  unsafe
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');

const printClinicalSummary = (prediction: PredictionResponse, filename: string) => {
  const calProb = ((prediction.calibrated_probability ?? prediction.probability_mean) * 100).toFixed(1);
  const rawProb = ((prediction.raw_probability ?? prediction.probability_mean) * 100).toFixed(1);
  const zoneRows = ZONE_ORDER.map((z) => {
    const pct = ((prediction.zone_activations?.[z] ?? 0) * 100).toFixed(1);
    return `<tr><td>${escapeHtml(z)}</td><td>${pct}%</td></tr>`;
  }).join('');

  const dicomRows = prediction.dicom_metadata
    ? `<p><strong>Anonymized DICOM:</strong> Modality=${escapeHtml(prediction.dicom_metadata.modality || 'N/A')}, View=${escapeHtml(prediction.dicom_metadata.view_position || 'N/A')}, Age=${escapeHtml(prediction.dicom_metadata.patient_age_raw || 'Unknown')}, Sex=${escapeHtml(prediction.dicom_metadata.patient_sex || 'N/A')} (PHI Stripped)</p>`
    : '';

  const html = `<!doctype html>
<html>
<head>
<meta charset="utf-8" />
<title>PneumoScan AI Clinical Triage Summary - ${escapeHtml(filename)}</title>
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
  .images img { width: 220px; height: 220px; object-fit: contain; border: 1px solid #cbd5e1; border-radius: 4px; }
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
      <div><strong>Triage Tier:</strong> ${escapeHtml(getTierChipLabel(prediction.tier))} (${escapeHtml(prediction.predicted_label)})</div>
      <div><strong>Calibrated Score:</strong> ${calProb}% &plusmn; ${(prediction.uncertainty_std * 100).toFixed(2)}% (95% CI [${(prediction.ci_95_approx[0] * 100).toFixed(1)}%, ${(prediction.ci_95_approx[1] * 100).toFixed(1)}%])</div>
      <div><strong>Raw Probability (T=1.0):</strong> ${rawProb}% (Temperature T=${(prediction.temperature_applied ?? 1.0).toFixed(4)})</div>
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

const DiagnosticResultPanel: React.FC<DiagnosticPanelProps> = ({
  prediction,
  filename = 'uploaded_scan',
  titlePrefix,
  feedbackSummary,
  onFeedbackRecorded,
}) => {
  const [notes, setNotes] = useState<string>('');
  const [submittingFeedback, setSubmittingFeedback] = useState<boolean>(false);
  const [feedbackStatus, setFeedbackStatus] = useState<{ ok: boolean; msg: string } | null>(null);

  useEffect(() => {
    setFeedbackStatus(null);
    setNotes('');
  }, [prediction.scan_id, filename]);

  const handleSubmitVerdict = async (
    verdict: 'confirmed_ai' | 'false_positive' | 'false_negative' | 'uncertain_escalated',
    correctedLabel: string,
  ) => {
    setSubmittingFeedback(true);
    setFeedbackStatus(null);
    try {
      const res = await fetch('/feedback', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          scan_id: prediction.scan_id,
          filename,
          model_id: prediction.model_id,
          cohort: prediction.cohort_used,
          predicted_label: prediction.predicted_label,
          probability: prediction.calibrated_probability ?? prediction.probability_mean,
          confidence_tier: prediction.confidence_tier,
          dominant_zone: prediction.dominant_zone,
          clinician_verdict: verdict,
          corrected_label: correctedLabel,
          radiologist_notes: notes,
        }),
      });
      const json = await res.json();
      if (!res.ok) throw new Error(json.detail || `Feedback failed (${res.status})`);
      setFeedbackStatus({ ok: true, msg: `Logged '${verdict}' to clinical audit database.` });
      if (json.summary && onFeedbackRecorded) {
        onFeedbackRecorded(json.summary);
      }
    } catch (err: any) {
      setFeedbackStatus({ ok: false, msg: err?.message || 'Unable to log feedback' });
    } finally {
      setSubmittingFeedback(false);
    }
  };

  const confStyle = getConfidenceChipStyle(prediction.confidence_tier || 'Moderate Confidence');
  const zones = prediction.zone_activations || {};
  const barCutoffLow = prediction.calibrated_t_low ?? prediction.t_low;
  const barCutoffHigh = prediction.calibrated_t_high ?? prediction.t_high;
  const calProb = prediction.calibrated_probability ?? prediction.probability_mean;
  const rawProb = prediction.raw_probability ?? prediction.probability_mean;
  const tempApplied = prediction.temperature_applied;

  return (
    <Card sx={{ p: 3, border: '1px solid', borderColor: 'divider' }}>
      <Stack direction="row" justifyContent="space-between" alignItems="center" flexWrap="wrap" gap={1} sx={{ mb: 1.5 }}>
        <Box>
          {titlePrefix && (
            <Typography variant="overline" color="text.secondary" sx={{ fontWeight: 700, display: 'block' }}>
              {titlePrefix}
            </Typography>
          )}
        </Box>
        <Button
          size="small"
          variant="outlined"
          startIcon={<PrintOutlinedIcon />}
          onClick={() => printClinicalSummary(prediction, filename)}
          sx={{ textTransform: 'none', fontWeight: 600 }}
        >
          Print / Export Clinical Triage Summary
        </Button>
      </Stack>

      {/* Triage Status + TTA Uncertainty Header */}
      <Stack
        direction={{ xs: 'column', md: 'row' }}
        justifyContent="space-between"
        alignItems={{ xs: 'flex-start', md: 'center' }}
        spacing={2}
        sx={{ mb: 2.5 }}
      >
        <Box>
          <Stack direction="row" spacing={1} alignItems="center" flexWrap="wrap" useFlexGap>
            <Chip
              icon={
                prediction.tier === 'LOW_SCORE' ? (
                  <CheckCircleIcon fontSize="small" />
                ) : (
                  <WarningIcon fontSize="small" />
                )
              }
              label={getTierChipLabel(prediction.tier)}
              sx={{
                backgroundColor: prediction.color,
                color: '#fff',
                fontWeight: 700,
                fontSize: '0.85rem',
              }}
            />
            <Chip
              size="small"
              label={prediction.confidence_tier}
              sx={{
                backgroundColor: confStyle.bg,
                color: confStyle.fg,
                border: `1px solid ${confStyle.border}`,
                fontWeight: 600,
              }}
            />
            {prediction.runtime_used && (
              <Chip
                size="small"
                variant="outlined"
                label={`${prediction.runtime_used}${prediction.inference_latency_ms !== undefined ? ` • ${prediction.inference_latency_ms} ms` : ''}`}
                sx={{ fontWeight: 600 }}
              />
            )}
          </Stack>
          <Typography variant="caption" sx={{ display: 'block', mt: 0.75, color: 'text.secondary' }}>
            Model: <strong>{prediction.display_name || prediction.model_id}</strong> &bull; Cohort:{' '}
            <strong>{prediction.cohort_used}</strong> ({prediction.cohort_routing_source}) &bull;{' '}
            {prediction.operating_band_display}
          </Typography>
          <Typography variant="caption" sx={{ display: 'block', color: 'text.secondary' }}>
            Calibrated Risk: <strong>{(calProb * 100).toFixed(1)}%</strong>
            {tempApplied !== undefined ? ` (T=${tempApplied.toFixed(4)})` : ''} &bull; Raw Model Score:{' '}
            <strong>{(rawProb * 100).toFixed(1)}%</strong>
          </Typography>
        </Box>

        <Box sx={{ textAlign: { xs: 'left', md: 'right' } }}>
          <Typography variant="h4" sx={{ fontWeight: 800, color: prediction.color, fontVariantNumeric: 'tabular-nums' }}>
            {(prediction.probability_mean * 100).toFixed(1)}%
            <Typography
              component="span"
              variant="body2"
              color="text.secondary"
              sx={{ ml: 0.75, fontWeight: 600 }}
            >
              ± {(prediction.uncertainty_std * 100).toFixed(2)}%
            </Typography>
          </Typography>
          <Typography variant="caption" color="text.secondary" sx={{ display: 'block' }}>
            {prediction.tta_enabled ? '5-Pass TTA Mean ± Std' : 'Single-Pass Score'} &bull; 95% Interval: [
            {(prediction.ci_95_approx[0] * 100).toFixed(1)}%, {(prediction.ci_95_approx[1] * 100).toFixed(1)}%]
          </Typography>
        </Box>
      </Stack>

      {/* Anonymized DICOM Metadata Badge (rendered only for DICOM uploads) */}
      {prediction.dicom_metadata && (
        <Paper
          variant="outlined"
          sx={{
            p: 1.5,
            mb: 2.5,
            borderRadius: 2,
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            flexWrap: 'wrap',
            gap: 1,
            backgroundColor: (t) =>
              t.palette.mode === 'light' ? 'rgba(15, 23, 42, 0.02)' : 'rgba(255, 255, 255, 0.03)',
          }}
        >
          <Stack direction="row" spacing={1} alignItems="center" flexWrap="wrap" useFlexGap>
            <ShieldOutlinedIcon fontSize="small" color="primary" />
            <Typography variant="caption" sx={{ fontWeight: 700 }}>
              Anonymized DICOM Header:
            </Typography>
            <Chip
              size="small"
              variant="outlined"
              label={`Modality: ${prediction.dicom_metadata.modality || 'N/A'}`}
            />
            <Chip
              size="small"
              variant="outlined"
              label={`View: ${prediction.dicom_metadata.view_position || 'N/A'}`}
            />
            <Chip
              size="small"
              variant="outlined"
              label={`Age: ${prediction.dicom_metadata.patient_age_raw || 'Unknown'}`}
            />
            <Chip
              size="small"
              variant="outlined"
              label={`Sex: ${prediction.dicom_metadata.patient_sex || 'N/A'}`}
            />
            <Chip
              size="small"
              variant="outlined"
              label={prediction.dicom_metadata.photometric_interpretation}
            />
          </Stack>
          {prediction.dicom_metadata.phi_stripped && (
            <Chip size="small" color="success" variant="outlined" label="PHI Stripped" sx={{ fontWeight: 600 }} />
          )}
        </Paper>
      )}

      {/* Calibrated Probability Bar with Threshold Marker(s) */}
      <Box sx={{ mb: 3 }}>
        <Box sx={{ display: 'flex', justifyContent: 'space-between', mb: 0.5 }}>
          <Typography variant="caption" color="text.secondary">
            0.0 (Normal)
          </Typography>
          <Typography variant="caption" sx={{ fontWeight: 700, color: 'primary.main' }}>
            {prediction.is_single_cutoff
              ? `Calibrated Cutoff: ${(barCutoffHigh * 100).toFixed(1)}%`
              : `Calibrated Band: T_low ${(barCutoffLow * 100).toFixed(1)}% – T_high ${(barCutoffHigh * 100).toFixed(1)}%`}
          </Typography>
          <Typography variant="caption" color="text.secondary">
            1.0 (Pneumonia)
          </Typography>
        </Box>
        <Box sx={{ position: 'relative', width: '100%', height: 12 }}>
          <LinearProgress
            variant="determinate"
            value={Math.min(100, Math.max(0, prediction.probability_mean * 100))}
            sx={{
              height: 12,
              borderRadius: 6,
              backgroundColor: (t) => (t.palette.mode === 'light' ? '#E2E8F0' : '#334155'),
              '& .MuiLinearProgress-bar': {
                backgroundColor: prediction.color,
                borderRadius: 6,
              },
            }}
          />
          {!prediction.is_single_cutoff && (
            <Box
              title={`Calibrated T_low = ${barCutoffLow.toFixed(4)}`}
              sx={{
                position: 'absolute',
                top: -3,
                left: `${barCutoffLow * 100}%`,
                width: 2,
                height: 18,
                backgroundColor: '#64748B',
                transform: 'translateX(-50%)',
              }}
            />
          )}
          <Box
            title={`Calibrated T_high = ${barCutoffHigh.toFixed(4)}`}
            sx={{
              position: 'absolute',
              top: -4,
              left: `${barCutoffHigh * 100}%`,
              width: 3,
              height: 20,
              backgroundColor: '#0F172A',
              borderRadius: 1,
              transform: 'translateX(-50%)',
              boxShadow: '0 0 4px rgba(255,255,255,0.8)',
            }}
          />
        </Box>
      </Box>

      {/* Structured Preliminary Screening Note & 6-Zone Anatomical Localization */}
      <Grid container spacing={2.5} sx={{ mb: 3 }}>
        <Grid item xs={12} md={6}>
          <Paper
            elevation={0}
            sx={{
              p: 2,
              height: '100%',
              borderRadius: 2,
              backgroundColor: (t) =>
                t.palette.mode === 'light' ? 'rgba(15, 23, 42, 0.025)' : 'rgba(255, 255, 255, 0.03)',
              border: '1px solid',
              borderColor: 'divider',
              display: 'flex',
              flexDirection: 'column',
              justifyContent: 'space-between',
            }}
          >
            <Box>
              <Typography variant="subtitle2" sx={{ fontWeight: 700, mb: 1 }}>
                Structured Preliminary Screening Note
              </Typography>
              <Typography variant="body2" sx={{ lineHeight: 1.55, mb: 1.5 }}>
                {prediction.screening_note || prediction.recommendation}
              </Typography>
            </Box>
            <Typography variant="caption" color="text.secondary" sx={{ fontWeight: 600 }}>
              Model output, requires radiologist review.
            </Typography>
          </Paper>
        </Grid>

        <Grid item xs={12} md={6}>
          <Paper
            elevation={0}
            sx={{
              p: 2,
              height: '100%',
              borderRadius: 2,
              border: '1px solid',
              borderColor: 'divider',
            }}
          >
            <Stack direction="row" justifyContent="space-between" alignItems="center" sx={{ mb: 1.25 }}>
              <Typography variant="subtitle2" sx={{ fontWeight: 700 }}>
                6-Zone Lung Saliency Distribution
              </Typography>
              <Chip
                size="small"
                variant="outlined"
                color="primary"
                label={`Peak: ${prediction.dominant_zone}`}
                sx={{ fontWeight: 600 }}
              />
            </Stack>
            <Grid container spacing={1.25}>
              {ZONE_ORDER.map((zone) => {
                const share = zones[zone] ?? 0;
                const pct = share * 100;
                const isDominant = zone === prediction.dominant_zone;
                return (
                  <Grid item xs={6} key={zone}>
                    <Box sx={{ display: 'flex', justifyContent: 'space-between', mb: 0.25 }}>
                      <Typography
                        variant="caption"
                        sx={{ fontWeight: isDominant ? 700 : 500, color: isDominant ? 'primary.main' : 'text.secondary' }}
                      >
                        {zone}
                      </Typography>
                      <Typography variant="caption" sx={{ fontWeight: 700, fontVariantNumeric: 'tabular-nums' }}>
                        {pct.toFixed(1)}%
                      </Typography>
                    </Box>
                    <LinearProgress
                      variant="determinate"
                      value={Math.min(100, pct)}
                      sx={{
                        height: 6,
                        borderRadius: 3,
                        backgroundColor: (t) => (t.palette.mode === 'light' ? '#E2E8F0' : '#334155'),
                        '& .MuiLinearProgress-bar': {
                          backgroundColor: isDominant ? prediction.color : '#64748B',
                          borderRadius: 3,
                        },
                      }}
                    />
                  </Grid>
                );
              })}
            </Grid>
          </Paper>
        </Grid>
      </Grid>

      {/* Interactive Saliency Visualizer */}
      <Typography variant="subtitle1" sx={{ fontWeight: 700, mb: 1 }}>
        Grad-CAM++ Anatomical Attention Heatmap
      </Typography>
      <ImageCompareSlider
        originalBase64={prediction.original_image_base64}
        overlayBase64={prediction.overlay_image_base64}
        heatmapBase64={prediction.heatmap_base64}
      />

      {/* Clinician-in-the-Loop Audit Feedback Panel */}
      <Divider sx={{ my: 3 }} />
      <Paper
        elevation={0}
        sx={{
          p: 2,
          borderRadius: 2,
          border: '1px solid',
          borderColor: 'divider',
          backgroundColor: (t) =>
            t.palette.mode === 'light' ? 'rgba(15, 23, 42, 0.02)' : 'rgba(255, 255, 255, 0.02)',
        }}
      >
        <Stack direction={{ xs: 'column', sm: 'row' }} justifyContent="space-between" alignItems={{ xs: 'flex-start', sm: 'center' }} sx={{ mb: 1.5 }} gap={1}>
          <Box>
            <Typography variant="subtitle2" sx={{ fontWeight: 700 }}>
              Radiologist Review &amp; Audit Feedback
            </Typography>
            <Typography variant="caption" color="text.secondary">
              Log final clinical over-read into local audit telemetry (Model output, requires radiologist review).
            </Typography>
          </Box>
          {feedbackSummary && (
            <Chip
              size="small"
              variant="outlined"
              label={`Audit Log: ${feedbackSummary.total_reviewed} reviewed${feedbackSummary.agreement_rate_pct !== null ? ` • ${feedbackSummary.agreement_rate_pct}% agreement` : ''}`}
              sx={{ fontWeight: 600 }}
            />
          )}
        </Stack>

        <TextField
          fullWidth
          size="small"
          label="Optional Radiologist Notes (e.g., pleural effusion mimic, RLL opacity)"
          value={notes}
          onChange={(e) => setNotes(e.target.value)}
          sx={{ mb: 1.5 }}
        />

        <Stack direction="row" spacing={1} flexWrap="wrap" useFlexGap>
          <Button
            size="small"
            variant="outlined"
            color="success"
            disabled={submittingFeedback}
            onClick={() => handleSubmitVerdict('confirmed_ai', prediction.predicted_label)}
            sx={{ textTransform: 'none', fontWeight: 600 }}
          >
            Confirm AI Assessment
          </Button>
          <Button
            size="small"
            variant="outlined"
            color="warning"
            disabled={submittingFeedback}
            onClick={() => handleSubmitVerdict('false_positive', 'NORMAL')}
            sx={{ textTransform: 'none', fontWeight: 600 }}
          >
            Flag False Positive
          </Button>
          <Button
            size="small"
            variant="outlined"
            color="error"
            disabled={submittingFeedback}
            onClick={() => handleSubmitVerdict('false_negative', 'PNEUMONIA')}
            sx={{ textTransform: 'none', fontWeight: 600 }}
          >
            Flag False Negative
          </Button>
        </Stack>

        {feedbackStatus && (
          <Alert severity={feedbackStatus.ok ? 'success' : 'error'} sx={{ mt: 1.5 }}>
            {feedbackStatus.msg}
          </Alert>
        )}
      </Paper>
    </Card>
  );
};

export const AnalyzePage: React.FC = () => {
  const [mode, setMode] = useState<'single' | 'batch'>('single');
  const [models, setModels] = useState<RegisteredModel[]>([]);
  const [selectedModelId, setSelectedModelId] = useState<string>('densenet_unified');
  const [cohort, setCohort] = useState<'auto' | 'adult' | 'pediatric'>('auto');
  const [runtime, setRuntime] = useState<'pytorch' | 'onnx'>('pytorch');
  const [enableTta, setEnableTta] = useState<boolean>(true);
  const [feedbackSummary, setFeedbackSummary] = useState<FeedbackSummary | null>(null);

  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [isLoading, setIsLoading] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [prediction, setPrediction] = useState<PredictionResponse | null>(null);

  const [demoSamples, setDemoSamples] = useState<DemoSample[]>([]);
  const [selectedDemo, setSelectedDemo] = useState<string>('');

  // Batch triage queue state
  const [batchFiles, setBatchFiles] = useState<File[]>([]);
  const [batchLoading, setBatchLoading] = useState<boolean>(false);
  const [batchError, setBatchError] = useState<string | null>(null);
  const [batchResponse, setBatchResponse] = useState<BatchResponse | null>(null);
  const [selectedBatchItem, setSelectedBatchItem] = useState<BatchItem | null>(null);

  useEffect(() => {
    fetch('/models')
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => {
        if (data && Array.isArray(data.models)) {
          setModels(data.models);
          if (data.default_model_id) {
            setSelectedModelId(data.default_model_id);
          }
        }
      })
      .catch(() => {});

    fetch('/demo-samples')
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => {
        if (data && data.samples) {
          setDemoSamples(data.samples);
        }
      })
      .catch(() => {});

    fetch('/feedback/summary')
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => {
        if (data && typeof data.total_reviewed === 'number') {
          setFeedbackSummary(data);
        }
      })
      .catch(() => {});
  }, []);

  const selectedModelMeta = models.find((m) => m.model_id === selectedModelId);
  const onnxSupportedForModel = selectedModelMeta ? Boolean(selectedModelMeta.onnx_available) : selectedModelId === 'densenet_unified';

  const runPrediction = async (
    fileToUpload: File,
    modelIdOverride = selectedModelId,
    cohortOverride = cohort,
    ttaOverride = enableTta,
    runtimeOverride = runtime,
  ) => {
    setIsLoading(true);
    setErrorMsg(null);
    const formData = new FormData();
    formData.append('file', fileToUpload);

    const params = new URLSearchParams({
      model_id: modelIdOverride,
      cohort: cohortOverride,
      enable_tta: String(ttaOverride),
      runtime: runtimeOverride,
    });

    try {
      const res = await fetch(`/predict?${params.toString()}`, {
        method: 'POST',
        body: formData,
      });

      if (!res.ok) {
        const errJson = await res.json().catch(() => ({}));
        throw new Error(errJson.detail || `Server returned error status ${res.status}`);
      }

      const data: PredictionResponse = await res.json();
      setPrediction(data);
    } catch (err: any) {
      setErrorMsg(err.message || 'Prediction failed');
    } finally {
      setIsLoading(false);
    }
  };

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      const file = e.target.files[0];
      setSelectedFile(file);
      setSelectedDemo('');
      setErrorMsg(null);
      runPrediction(file);
    }
  };

  const handleDemoSelect = async (demoFn: string) => {
    setSelectedDemo(demoFn);
    setErrorMsg(null);
    setIsLoading(true);

    try {
      const resp = await fetch(`/demo-samples/${demoFn}`);
      if (!resp.ok) throw new Error('Failed to fetch demo sample file');
      const blob = await resp.blob();
      const file = new File([blob], demoFn, { type: blob.type || 'image/jpeg' });
      setSelectedFile(file);
      await runPrediction(file);
    } catch (err: any) {
      setErrorMsg(err.message || 'Error loading demo sample');
      setIsLoading(false);
    }
  };

  const handleModelChange = (newModelId: string) => {
    setSelectedModelId(newModelId);
    const meta = models.find((m) => m.model_id === newModelId);
    const nextRuntime: 'pytorch' | 'onnx' = meta && !meta.onnx_available && runtime === 'onnx' ? 'pytorch' : runtime;
    if (nextRuntime !== runtime) {
      setRuntime(nextRuntime);
    }
    if (mode === 'single' && selectedFile) {
      runPrediction(selectedFile, newModelId, cohort, enableTta, nextRuntime);
    }
  };

  const handleCohortChange = (newCohort: 'auto' | 'adult' | 'pediatric') => {
    setCohort(newCohort);
    if (mode === 'single' && selectedFile) {
      runPrediction(selectedFile, selectedModelId, newCohort, enableTta, runtime);
    }
  };

  const handleRuntimeChange = (newRuntime: 'pytorch' | 'onnx') => {
    setRuntime(newRuntime);
    if (mode === 'single' && selectedFile) {
      runPrediction(selectedFile, selectedModelId, cohort, enableTta, newRuntime);
    }
  };

  const handleTtaToggle = (checked: boolean) => {
    setEnableTta(checked);
    if (mode === 'single' && selectedFile) {
      runPrediction(selectedFile, selectedModelId, cohort, checked, runtime);
    }
  };

  const handleBatchFilesChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (!e.target.files) return;
    const picked = Array.from(e.target.files);
    if (picked.length > MAX_BATCH_SCANS) {
      setBatchError(`Selected ${picked.length} files. Maximum allowed per triage batch is ${MAX_BATCH_SCANS}.`);
      setBatchFiles(picked.slice(0, MAX_BATCH_SCANS));
    } else {
      setBatchError(null);
      setBatchFiles(picked);
    }
  };

  const runBatchTriage = async () => {
    if (batchFiles.length === 0) return;
    setBatchLoading(true);
    setBatchError(null);

    const formData = new FormData();
    batchFiles.forEach((f) => formData.append('files', f));

    const params = new URLSearchParams({
      model_id: selectedModelId,
      cohort,
      enable_tta: String(enableTta),
      runtime,
    });

    try {
      const res = await fetch(`/predict-batch?${params.toString()}`, {
        method: 'POST',
        body: formData,
      });
      if (!res.ok) {
        const errJson = await res.json().catch(() => ({}));
        throw new Error(errJson.detail || `Batch triage returned error ${res.status}`);
      }
      const data: BatchResponse = await res.json();
      setBatchResponse(data);
      setSelectedBatchItem(data.results[0] || null);
    } catch (err: any) {
      setBatchError(err.message || 'Batch triage failed');
    } finally {
      setBatchLoading(false);
    }
  };

  return (
    <Box sx={{ maxWidth: 1280, mx: 'auto', p: { xs: 2, md: 3 } }}>
      <DisclaimerBanner />

      {/* Model, Cohort & TTA Control Bar */}
      <Card sx={{ mb: 3, p: 2, border: '1px solid', borderColor: 'divider' }} elevation={0}>
        <Stack
          direction={{ xs: 'column', lg: 'row' }}
          spacing={2}
          alignItems={{ xs: 'stretch', lg: 'center' }}
          justifyContent="space-between"
        >
          <Stack direction={{ xs: 'column', sm: 'row' }} spacing={2} alignItems={{ xs: 'stretch', sm: 'center' }} sx={{ flex: 1 }}>
            <FormControl size="small" sx={{ minWidth: 270 }}>
              <InputLabel id="model-select-label">Inference Backbone</InputLabel>
              <Select
                labelId="model-select-label"
                value={selectedModelId}
                label="Inference Backbone"
                onChange={(e) => handleModelChange(e.target.value)}
              >
                {models.length > 0 ? (
                  models.map((m) => (
                    <MenuItem key={m.model_id} value={m.model_id}>
                      {m.display_name} (Cutoff: {m.operating_cutoff.toFixed(4)})
                    </MenuItem>
                  ))
                ) : (
                  <MenuItem value="densenet_unified">V2 Unified DenseNet-121 (Pediatric + Adult)</MenuItem>
                )}
              </Select>
            </FormControl>

            <FormControl size="small" sx={{ minWidth: 190 }}>
              <InputLabel id="cohort-select-label">Cohort Threshold</InputLabel>
              <Select
                labelId="cohort-select-label"
                value={cohort}
                label="Cohort Threshold"
                onChange={(e) => handleCohortChange(e.target.value as 'auto' | 'adult' | 'pediatric')}
              >
                <MenuItem value="auto">Auto (DICOM Age / Unified)</MenuItem>
                <MenuItem value="adult">Adult (&ge; 18y)</MenuItem>
                <MenuItem value="pediatric">Pediatric (&lt; 18y)</MenuItem>
              </Select>
            </FormControl>

            <FormControl size="small" sx={{ minWidth: 205 }}>
              <InputLabel id="runtime-select-label">CPU Runtime</InputLabel>
              <Select
                labelId="runtime-select-label"
                value={runtime}
                label="CPU Runtime"
                onChange={(e) => handleRuntimeChange(e.target.value as 'pytorch' | 'onnx')}
              >
                <MenuItem value="pytorch">PyTorch FP32</MenuItem>
                <MenuItem value="onnx" disabled={!onnxSupportedForModel}>
                  ONNX FP32 Accelerated{!onnxSupportedForModel ? ' (N/A for backbone)' : ''}
                </MenuItem>
              </Select>
            </FormControl>

            <FormControlLabel
              control={
                <Switch
                  checked={enableTta}
                  onChange={(e) => handleTtaToggle(e.target.checked)}
                  color="primary"
                />
              }
              label={
                <Typography variant="body2" sx={{ fontWeight: 600 }}>
                  5-Pass TTA Uncertainty
                </Typography>
              }
              sx={{ ml: 0 }}
            />
          </Stack>

          <ToggleButtonGroup
            size="small"
            color="primary"
            exclusive
            value={mode}
            onChange={(_, val) => {
              if (val) setMode(val);
            }}
          >
            <ToggleButton value="single" sx={{ textTransform: 'none', fontWeight: 600, px: 2 }}>
              <ViewSidebarOutlinedIcon fontSize="small" sx={{ mr: 0.75 }} />
              Single Scan
            </ToggleButton>
            <ToggleButton value="batch" sx={{ textTransform: 'none', fontWeight: 600, px: 2 }}>
              <QueueIcon fontSize="small" sx={{ mr: 0.75 }} />
              Batch Triage Queue
            </ToggleButton>
          </ToggleButtonGroup>
        </Stack>
      </Card>

      {mode === 'single' ? (
        <Grid container spacing={3}>
          {/* Left Column: Upload & Demo Picker */}
          <Grid item xs={12} md={4}>
            <Card sx={{ height: '100%', display: 'flex', flexDirection: 'column', border: '1px solid', borderColor: 'divider' }}>
              <CardContent sx={{ flex: 1, p: 3 }}>
                <Typography variant="h6" sx={{ fontWeight: 700, mb: 0.5 }}>
                  Input Radiograph
                </Typography>
                <Typography variant="body2" color="text.secondary" sx={{ mb: 2.5 }}>
                  Upload PNG, JPEG, or DICOM (<code>.dcm</code>) chest scan (&lt;15MB) or select a cohort sample.
                </Typography>

                {/* Upload Drop Zone */}
                <Paper
                  variant="outlined"
                  component="label"
                  sx={{
                    display: 'flex',
                    flexDirection: 'column',
                    alignItems: 'center',
                    justifyContent: 'center',
                    p: 3,
                    mb: 2.5,
                    borderRadius: 2.5,
                    borderStyle: 'dashed',
                    borderWidth: 2,
                    borderColor: 'primary.main',
                    backgroundColor: (t) =>
                      t.palette.mode === 'light' ? 'rgba(25, 118, 210, 0.03)' : 'rgba(25, 118, 210, 0.08)',
                    cursor: 'pointer',
                    transition: 'all 0.2s',
                    '&:hover': {
                      backgroundColor: (t) =>
                        t.palette.mode === 'light' ? 'rgba(25, 118, 210, 0.07)' : 'rgba(25, 118, 210, 0.15)',
                    },
                  }}
                >
                  <input type="file" accept="image/jpeg,image/png,.dcm,.dicom" hidden onChange={handleFileChange} />
                  <CloudUploadIcon sx={{ fontSize: 42, color: 'primary.main', mb: 1 }} />
                  <Typography variant="subtitle2" sx={{ fontWeight: 600 }}>
                    Click or drop scan here
                  </Typography>
                  <Typography variant="caption" color="text.secondary">
                    Supports .png, .jpg, .jpeg, .dcm
                  </Typography>
                  {selectedFile && (
                    <Chip size="small" label={selectedFile.name} sx={{ mt: 1.5, maxWidth: '100%' }} />
                  )}
                </Paper>

                <Divider sx={{ my: 2 }}>
                  <Typography variant="caption" color="text.secondary">
                    OR TEST DEMO COHORT
                  </Typography>
                </Divider>

                <FormControl fullWidth size="small" sx={{ mb: 2 }}>
                  <InputLabel id="demo-sample-label">Select Demo Case</InputLabel>
                  <Select
                    labelId="demo-sample-label"
                    value={selectedDemo}
                    label="Select Demo Case"
                    onChange={(e) => handleDemoSelect(e.target.value)}
                  >
                    {demoSamples.map((s) => (
                      <MenuItem key={s.demo_filename} value={s.demo_filename}>
                        {s.ground_truth_class} ({s.subtype}) - Patient {s.patient_id}
                      </MenuItem>
                    ))}
                  </Select>
                </FormControl>

                <Stack direction="row" spacing={1} sx={{ mb: 2 }}>
                  <Button
                    size="small"
                    variant="outlined"
                    color="success"
                    fullWidth
                    onClick={() => {
                      const norm = demoSamples.find((s) => s.ground_truth_class === 'NORMAL');
                      if (norm) handleDemoSelect(norm.demo_filename);
                    }}
                  >
                    Normal Sample
                  </Button>
                  <Button
                    size="small"
                    variant="outlined"
                    color="error"
                    fullWidth
                    onClick={() => {
                      const pneu = demoSamples.find((s) => s.ground_truth_class === 'PNEUMONIA');
                      if (pneu) handleDemoSelect(pneu.demo_filename);
                    }}
                  >
                    Pneumonia Sample
                  </Button>
                </Stack>

                {isLoading && (
                  <Box sx={{ display: 'flex', alignItems: 'center', gap: 1.5, my: 2 }}>
                    <CircularProgress size={20} />
                    <Typography variant="body2" color="text.secondary">
                      Running {enableTta ? '5-pass TTA' : 'single-pass'} inference &amp; Grad-CAM++...
                    </Typography>
                  </Box>
                )}

                {errorMsg && (
                  <Alert severity="error" sx={{ mt: 1 }}>
                    {errorMsg}
                  </Alert>
                )}
              </CardContent>
            </Card>
          </Grid>

          {/* Right Column: Interactive Visualizer & V2 Diagnostics */}
          <Grid item xs={12} md={8}>
            {prediction ? (
              <DiagnosticResultPanel
                prediction={prediction}
                filename={selectedFile?.name || selectedDemo || 'uploaded_scan'}
                feedbackSummary={feedbackSummary}
                onFeedbackRecorded={setFeedbackSummary}
              />
            ) : (
              <Card
                sx={{
                  height: '100%',
                  minHeight: 460,
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  p: 4,
                  textAlign: 'center',
                  border: '1px solid',
                  borderColor: 'divider',
                }}
              >
                <Box sx={{ maxWidth: 420 }}>
                  <ScienceIcon sx={{ fontSize: 56, color: 'text.secondary', opacity: 0.4, mb: 2 }} />
                  <Typography variant="h6" sx={{ fontWeight: 700, mb: 1 }}>
                    No Radiograph Loaded
                  </Typography>
                  <Typography variant="body2" color="text.secondary">
                    Upload a PNG, JPEG, or hospital DICOM (<code>.dcm</code>) chest radiograph or pick a demo
                    case to inspect calibrated triage probabilities, 5-pass TTA uncertainty, and 6-zone Grad-CAM++ maps.
                  </Typography>
                </Box>
              </Card>
            )}
          </Grid>
        </Grid>
      ) : (
        /* Batch Triage Queue Worklist Mode */
        <Stack spacing={3}>
          <Card sx={{ p: 3, border: '1px solid', borderColor: 'divider' }}>
            <Stack
              direction={{ xs: 'column', md: 'row' }}
              spacing={2}
              alignItems={{ xs: 'stretch', md: 'center' }}
              justifyContent="space-between"
            >
              <Box>
                <Typography variant="h6" sx={{ fontWeight: 700 }}>
                  Radiology Priority Triage Queue (Up to {MAX_BATCH_SCANS} Scans)
                </Typography>
                <Typography variant="body2" color="text.secondary">
                  Scores multi-scan batches (PNG/JPEG/DICOM) and ranks elevated and uncertain radiographs for
                  priority radiologist review. Model output, requires radiologist review.
                </Typography>
              </Box>
              <Stack direction="row" spacing={1.5} alignItems="center">
                <Button variant="outlined" component="label" startIcon={<CloudUploadIcon />}>
                  Select Scans ({batchFiles.length}/{MAX_BATCH_SCANS})
                  <input
                    type="file"
                    multiple
                    accept="image/jpeg,image/png,.dcm,.dicom"
                    hidden
                    onChange={handleBatchFilesChange}
                  />
                </Button>
                <Button
                  variant="contained"
                  disabled={batchFiles.length === 0 || batchLoading}
                  onClick={runBatchTriage}
                >
                  {batchLoading ? 'Triaging...' : 'Run Priority Triage'}
                </Button>
              </Stack>
            </Stack>

            {batchError && (
              <Alert severity="error" sx={{ mt: 2 }}>
                {batchError}
              </Alert>
            )}

            {batchLoading && (
              <Box sx={{ display: 'flex', alignItems: 'center', gap: 1.5, mt: 2 }}>
                <CircularProgress size={20} />
                <Typography variant="body2" color="text.secondary">
                  Scoring {batchFiles.length} scans with {selectedModelId}...
                </Typography>
              </Box>
            )}

            {batchResponse && (
              <Box sx={{ mt: 3 }}>
                <Stack direction="row" spacing={1.5} alignItems="center" flexWrap="wrap" useFlexGap sx={{ mb: 2 }}>
                  <Chip label={`Total Screened: ${batchResponse.count}`} variant="outlined" />
                  <Chip label={`Pneumonia: ${batchResponse.summary.pneumonia_count}`} color="error" size="small" />
                  <Chip label={`Uncertain: ${batchResponse.summary.uncertain_count}`} color="warning" size="small" />
                  <Chip label={`Normal: ${batchResponse.summary.normal_count}`} color="success" size="small" />
                  <Typography variant="caption" color="text.secondary" sx={{ ml: 'auto', fontWeight: 600 }}>
                    {batchResponse.disclaimer}
                  </Typography>
                </Stack>

                <TableContainer component={Paper} elevation={0} sx={{ border: '1px solid', borderColor: 'divider', borderRadius: 2 }}>
                  <Table size="small">
                    <TableHead sx={{ backgroundColor: (t) => (t.palette.mode === 'light' ? '#F8FAFC' : '#1E293B') }}>
                      <TableRow>
                        <TableCell sx={{ fontWeight: 700 }}>Priority</TableCell>
                        <TableCell sx={{ fontWeight: 700 }}>Scan Filename</TableCell>
                        <TableCell sx={{ fontWeight: 700 }}>Triage Category</TableCell>
                        <TableCell sx={{ fontWeight: 700 }}>Score (Mean ± Std)</TableCell>
                        <TableCell sx={{ fontWeight: 700 }}>Confidence Tier</TableCell>
                        <TableCell sx={{ fontWeight: 700 }}>Dominant Lung Zone</TableCell>
                        <TableCell sx={{ fontWeight: 700 }}>Cohort</TableCell>
                      </TableRow>
                    </TableHead>
                    <TableBody>
                      {batchResponse.results.map((item) => {
                        const catChip = getTriageCategoryChip(item.triage_category);
                        const isSelected =
                          selectedBatchItem?.worklist_rank === item.worklist_rank &&
                          selectedBatchItem?.filename === item.filename;
                        return (
                          <TableRow
                            key={`${item.worklist_rank}-${item.filename}`}
                            hover
                            selected={isSelected}
                            onClick={() => setSelectedBatchItem(item)}
                            sx={{ cursor: 'pointer' }}
                          >
                            <TableCell sx={{ fontWeight: 700, fontVariantNumeric: 'tabular-nums' }}>
                              #{item.worklist_rank}
                            </TableCell>
                            <TableCell sx={{ fontWeight: 600 }}>{item.filename}</TableCell>
                            <TableCell>
                              <Chip size="small" color={catChip.color} label={catChip.label} sx={{ fontWeight: 600 }} />
                            </TableCell>
                            <TableCell sx={{ fontVariantNumeric: 'tabular-nums' }}>
                              {(item.probability_mean * 100).toFixed(1)}% ± {(item.uncertainty_std * 100).toFixed(2)}%
                            </TableCell>
                            <TableCell>{item.confidence_tier}</TableCell>
                            <TableCell>{item.dominant_zone}</TableCell>
                            <TableCell>{item.cohort_used}</TableCell>
                          </TableRow>
                        );
                      })}
                    </TableBody>
                  </Table>
                </TableContainer>
              </Box>
            )}
          </Card>

          {selectedBatchItem && (
            <DiagnosticResultPanel
              prediction={selectedBatchItem}
              filename={selectedBatchItem.filename}
              titlePrefix={`Selected Worklist Priority #${selectedBatchItem.worklist_rank} — ${selectedBatchItem.filename}`}
              feedbackSummary={feedbackSummary}
              onFeedbackRecorded={setFeedbackSummary}
            />
          )}
        </Stack>
      )}
    </Box>
  );
};
