import React, { useState, useEffect } from 'react';
import {
  Alert,
  Box,
  Card,
  CircularProgress,
  Typography,
  Grid,
  Paper,
  Stack,
} from '@mui/material';
import ChildCareIcon from '@mui/icons-material/ChildCare';
import CropFreeIcon from '@mui/icons-material/CropFree';
import TuneIcon from '@mui/icons-material/Tune';
import MedicalServicesIcon from '@mui/icons-material/MedicalServices';
import { DisclaimerBanner } from '../components/DisclaimerBanner';

const fmtNum = (val: number | null | undefined, digits = 4): string =>
  typeof val === 'number' && !Number.isNaN(val) ? val.toFixed(digits) : 'N/A';

const fmtPct = (val: number | null | undefined, digits = 0): string =>
  typeof val === 'number' && !Number.isNaN(val) ? `${(val * 100).toFixed(digits)}%` : 'N/A';

export const LimitationsPage: React.FC = () => {
  const [metricsData, setMetricsData] = useState<any>(null);
  const [isLoading, setIsLoading] = useState<boolean>(true);
  const [fetchError, setFetchError] = useState<string | null>(null);

  useEffect(() => {
    fetch('/metrics')
      .then((res) => {
        if (!res.ok) {
          throw new Error(`Backend returned status ${res.status}`);
        }
        return res.json();
      })
      .then((data) => {
        setMetricsData(data);
        setIsLoading(false);
      })
      .catch((err) => {
        setFetchError(err?.message || 'Unable to load verified metrics from backend');
        setIsLoading(false);
      });
  }, []);

  if (isLoading) {
    return (
      <Box sx={{ display: 'flex', justifyContent: 'center', p: 8 }}>
        <CircularProgress />
      </Box>
    );
  }

  const tm = metricsData?.test_metrics;
  const thresholds = metricsData?.thresholds;
  const statsBaseline = metricsData?.shortcut_stats_baseline;
  const auditModels = metricsData?.shortcut_audit?.models;

  const operatingCutoff = thresholds?.t_high ?? tm?.operating_threshold;
  const bandEmpty = thresholds?.band_empty ?? tm?.triage_distribution?.band_empty;
  const targetRecall = thresholds?.target_recall;
  const targetSpec = thresholds?.target_specificity;

  const borderLrAuc = statsBaseline?.outer_10pct_border_ring_baseline?.test_roc_auc;
  const wholeLrAuc = statsBaseline?.whole_image_baseline?.test_roc_auc;
  const dnBorderAuc = auditModels?.densenet_border_only?.test_roc_auc;
  const dnCenterAuc = auditModels?.densenet_center_only?.test_roc_auc;
  const dnFullAuc = auditModels?.densenet_full?.test_roc_auc;

  return (
    <Box sx={{ maxWidth: 1280, mx: 'auto', p: { xs: 2, md: 3 } }}>
      <DisclaimerBanner />

      <Box sx={{ mb: 4 }}>
        <Typography variant="h4" sx={{ fontWeight: 800, mb: 1 }}>
          Clinical Limitations &amp; Dataset Scope
        </Typography>
        <Typography variant="body1" color="text.secondary">
          Documenting dataset provenance, demographic boundaries, operating cutoff characteristics, and mandatory clinical
          guardrails. All referenced metrics load dynamically from <code>GET /metrics</code>.
        </Typography>
      </Box>

      {fetchError && (
        <Alert severity="error" sx={{ mb: 3, borderRadius: 2 }}>
          <strong>Unable to load verified metrics from backend.</strong> ({fetchError})
        </Alert>
      )}

      <Grid container spacing={3}>
        {/* Limitation 1: Pediatric Cohort */}
        <Grid item xs={12} md={6}>
          <Card sx={{ height: '100%', p: 3, borderLeft: '4px solid #1976D2' }}>
            <Stack direction="row" spacing={1.5} alignItems="center" sx={{ mb: 2 }}>
              <Box sx={{ p: 1, borderRadius: 2, backgroundColor: 'primary.light', color: '#fff' }}>
                <ChildCareIcon />
              </Box>
              <Typography variant="h6" sx={{ fontWeight: 700 }}>
                1. Pediatric Single-Source Cohort
              </Typography>
            </Stack>
            <Typography variant="body2" color="text.secondary" paragraph>
              The training and evaluation sets are derived entirely from pediatric patients (ages 1–5 years) at
              Guangzhou Women and Children&apos;s Medical Center (test split: {tm?.test_samples_count ?? 'N/A'} images across{' '}
              {tm?.test_unique_patients_count ?? 'N/A'} unique patients). Pediatric chest anatomy, cardiothoracic ratios,
              and thymic shadows differ markedly from adult anatomy.
            </Typography>
            <Alert severity="warning" sx={{ borderRadius: 2 }}>
              <strong>Domain Boundary:</strong> The model has not been validated on adult chest radiographs,
              immunocompromised populations, or ICU bedside anteroposterior (AP) portable scans. Out-of-distribution (OOD)
              performance may degrade.
            </Alert>
          </Card>
        </Grid>

        {/* Limitation 2: Spatial Shortcut Audit & Preprocessing */}
        <Grid item xs={12} md={6}>
          <Card sx={{ height: '100%', p: 3, borderLeft: '4px solid #ED6C02' }}>
            <Stack direction="row" spacing={1.5} alignItems="center" sx={{ mb: 2 }}>
              <Box sx={{ p: 1, borderRadius: 2, backgroundColor: 'warning.light', color: '#fff' }}>
                <CropFreeIcon />
              </Box>
              <Typography variant="h6" sx={{ fontWeight: 700 }}>
                2. Dataset Shortcut Audit &amp; Preprocessing
              </Typography>
            </Stack>
            <Typography variant="body2" color="text.secondary" paragraph>
              A non-deep-learning image-statistics logistic regression baseline achieved Test ROC-AUC of{' '}
              <strong>{fmtNum(borderLrAuc, 4)}</strong> on the outer 10% border ring alone (and{' '}
              <strong>{fmtNum(wholeLrAuc, 4)}</strong> on whole-image intensity histograms). In masked DenseNet-121
              audits, border-only input achieved <strong>{fmtNum(dnBorderAuc, 4)}</strong> AUC, center-only achieved{' '}
              <strong>{fmtNum(dnCenterAuc, 4)}</strong> AUC, and full-image input achieved{' '}
              <strong>{fmtNum(dnFullAuc, 4)}</strong> AUC.
            </Typography>
            <Paper
              variant="outlined"
              sx={{
                p: 2,
                borderRadius: 2,
                backgroundColor: (t) => (t.palette.mode === 'light' ? '#FFFBEB' : '#2D2312'),
              }}
            >
              <Typography variant="caption" sx={{ fontWeight: 600 }}>
                <strong>Preprocessing &amp; Audit Caution:</strong> A standardized 5% border crop + CLAHE contrast
                preprocessing pipeline is applied consistently across training, validation, and inference. Because
                peripheral ring features remain above chance, external multi-center validation is required before
                clinical deployment.
              </Typography>
            </Paper>
          </Card>
        </Grid>

        {/* Limitation 3: Operating Cutoff */}
        <Grid item xs={12} md={6}>
          <Card sx={{ height: '100%', p: 3, borderLeft: '4px solid #2E7D32' }}>
            <Stack direction="row" spacing={1.5} alignItems="center" sx={{ mb: 2 }}>
              <Box sx={{ p: 1, borderRadius: 2, backgroundColor: 'success.light', color: '#fff' }}>
                <TuneIcon />
              </Box>
              <Typography variant="h6" sx={{ fontWeight: 700 }}>
                3. Single Operating Cutoff (Band Not Needed)
              </Typography>
            </Stack>
            <Typography variant="body2" color="text.secondary" paragraph>
              Validation tuning determined that a single operating threshold (
              <strong>{fmtNum(operatingCutoff, 4)}</strong>) simultaneously satisfies the target sensitivity (
              &ge;{fmtPct(targetRecall, 0)}) and specificity (&ge;{fmtPct(targetSpec, 0)}). Consequently, the
              dual-threshold triage band is empty (<code>band_empty: {String(bandEmpty ?? 'N/A')}</code>) and
              indeterminate referrals are not generated.
            </Typography>
            <Typography variant="body2" color="text.secondary">
              While simplifying triage into elevated vs. low probability tiers, subtle borderline cases near the
              calibrated operating cutoff depend on routine secondary radiologist review.
            </Typography>
          </Card>
        </Grid>

        {/* Limitation 4: Radiologist in the Loop */}
        <Grid item xs={12} md={6}>
          <Card sx={{ height: '100%', p: 3, borderLeft: '4px solid #D32F2F' }}>
            <Stack direction="row" spacing={1.5} alignItems="center" sx={{ mb: 2 }}>
              <Box sx={{ p: 1, borderRadius: 2, backgroundColor: 'error.light', color: '#fff' }}>
                <MedicalServicesIcon />
              </Box>
              <Typography variant="h6" sx={{ fontWeight: 700 }}>
                4. Mandatory Radiologist Review
              </Typography>
            </Stack>
            <Typography variant="body2" color="text.secondary" paragraph>
              <strong>Model output, requires radiologist review.</strong> PneumoScan AI is engineered strictly as an
              investigational prioritization aid. Saliency maps (Grad-CAM++) highlight mathematical gradient
              associations and must not be interpreted as anatomical segmentation or bacteriological proof.
            </Typography>
            <Alert severity="error" sx={{ borderRadius: 2 }}>
              <strong>Clinical Guardrail:</strong> Never make unilateral therapeutic decisions, antibiotic prescriptions,
              or hospital admissions based solely on PneumoScan output.
            </Alert>
          </Card>
        </Grid>
      </Grid>
    </Box>
  );
};
