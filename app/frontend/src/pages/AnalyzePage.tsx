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
  ToggleButton,
  ToggleButtonGroup,
  Typography,
} from '@mui/material';
import CheckCircleIcon from '@mui/icons-material/CheckCircle';
import CloudUploadIcon from '@mui/icons-material/CloudUpload';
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
  probability: number;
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
  titlePrefix?: string;
}

const DiagnosticResultPanel: React.FC<DiagnosticPanelProps> = ({ prediction, titlePrefix }) => {
  const confStyle = getConfidenceChipStyle(prediction.confidence_tier || 'Moderate Confidence');
  const zones = prediction.zone_activations || {};

  return (
    <Card sx={{ p: 3, border: '1px solid', borderColor: 'divider' }}>
      {titlePrefix && (
        <Typography variant="overline" color="text.secondary" sx={{ fontWeight: 700, display: 'block', mb: 1 }}>
          {titlePrefix}
        </Typography>
      )}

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
          </Stack>
          <Typography variant="caption" sx={{ display: 'block', mt: 0.75, color: 'text.secondary' }}>
            Model: <strong>{prediction.display_name || prediction.model_id}</strong> &bull; Cohort:{' '}
            <strong>{prediction.cohort_used}</strong> ({prediction.cohort_routing_source}) &bull;{' '}
            {prediction.operating_band_display}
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
              ? `Operating Cutoff: ${(prediction.t_high * 100).toFixed(1)}%`
              : `Band: T_low ${(prediction.t_low * 100).toFixed(1)}% – T_high ${(prediction.t_high * 100).toFixed(1)}%`}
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
              title={`T_low = ${prediction.t_low.toFixed(4)}`}
              sx={{
                position: 'absolute',
                top: -3,
                left: `${prediction.t_low * 100}%`,
                width: 2,
                height: 18,
                backgroundColor: '#64748B',
                transform: 'translateX(-50%)',
              }}
            />
          )}
          <Box
            title={`T_high = ${prediction.t_high.toFixed(4)}`}
            sx={{
              position: 'absolute',
              top: -4,
              left: `${prediction.t_high * 100}%`,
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
    </Card>
  );
};

export const AnalyzePage: React.FC = () => {
  const [mode, setMode] = useState<'single' | 'batch'>('single');
  const [models, setModels] = useState<RegisteredModel[]>([]);
  const [selectedModelId, setSelectedModelId] = useState<string>('densenet_unified');
  const [cohort, setCohort] = useState<'auto' | 'adult' | 'pediatric'>('auto');
  const [enableTta, setEnableTta] = useState<boolean>(true);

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
  }, []);

  const runPrediction = async (
    fileToUpload: File,
    modelIdOverride = selectedModelId,
    cohortOverride = cohort,
    ttaOverride = enableTta,
  ) => {
    setIsLoading(true);
    setErrorMsg(null);
    const formData = new FormData();
    formData.append('file', fileToUpload);

    const params = new URLSearchParams({
      model_id: modelIdOverride,
      cohort: cohortOverride,
      enable_tta: String(ttaOverride),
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
    if (mode === 'single' && selectedFile) {
      runPrediction(selectedFile, newModelId, cohort, enableTta);
    }
  };

  const handleCohortChange = (newCohort: 'auto' | 'adult' | 'pediatric') => {
    setCohort(newCohort);
    if (mode === 'single' && selectedFile) {
      runPrediction(selectedFile, selectedModelId, newCohort, enableTta);
    }
  };

  const handleTtaToggle = (checked: boolean) => {
    setEnableTta(checked);
    if (mode === 'single' && selectedFile) {
      runPrediction(selectedFile, selectedModelId, cohort, checked);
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
              <DiagnosticResultPanel prediction={prediction} />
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
              titlePrefix={`Selected Worklist Priority #${selectedBatchItem.worklist_rank} — ${selectedBatchItem.filename}`}
            />
          )}
        </Stack>
      )}
    </Box>
  );
};
