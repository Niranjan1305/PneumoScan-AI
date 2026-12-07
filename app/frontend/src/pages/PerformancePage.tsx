import React, { useState, useEffect } from 'react';
import {
  Alert,
  Box,
  Card,
  Typography,
  Grid,
  CircularProgress,
  Paper,
  Table,
  TableBody,
  TableCell,
  TableContainer,
  TableHead,
  TableRow,
  Chip,
  Stack,
} from '@mui/material';
import { DisclaimerBanner } from '../components/DisclaimerBanner';

const fmtNum = (val: number | null | undefined, digits = 4): string =>
  typeof val === 'number' && !Number.isNaN(val) ? val.toFixed(digits) : 'N/A';

const fmtPct = (val: number | null | undefined, digits = 1): string =>
  typeof val === 'number' && !Number.isNaN(val) ? `${(val * 100).toFixed(digits)}%` : 'N/A';

const fmtCiPair = (ci: [number, number] | null | undefined, digits = 4): string =>
  Array.isArray(ci) && ci.length === 2 && typeof ci[0] === 'number' && typeof ci[1] === 'number'
    ? `[${ci[0].toFixed(digits)}, ${ci[1].toFixed(digits)}]`
    : 'N/A';

export const PerformancePage: React.FC = () => {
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

  if (fetchError || !metricsData?.test_metrics || !metricsData?.confusion_matrix) {
    return (
      <Box sx={{ maxWidth: 1280, mx: 'auto', p: { xs: 2, md: 3 } }}>
        <DisclaimerBanner />
        <Alert severity="error" sx={{ borderRadius: 2 }}>
          <strong>Unable to load verified metrics from backend.</strong>{' '}
          {fetchError ? `(${fetchError})` : 'Missing required metrics artifacts from /metrics.'}
        </Alert>
      </Box>
    );
  }

  const tm = metricsData.test_metrics;
  const cm = metricsData.confusion_matrix;
  const comparison = Array.isArray(metricsData.comparison) ? metricsData.comparison : [];
  const subtype = metricsData.subtype_breakdown;
  const shortcutAudit = metricsData.shortcut_audit?.models ? Object.values(metricsData.shortcut_audit.models) : [];
  const ablations = Array.isArray(metricsData.ablation_summary?.variants) ? metricsData.ablation_summary.variants : [];
  const v2DomainShift = metricsData.v2_domain_shift;
  const v2Comparisons = Array.isArray(v2DomainShift?.comparisons) ? v2DomainShift.comparisons : [];
  const v2Deltas = v2DomainShift?.measured_deltas;
  const v2Gradcam = metricsData.v2_gradcam_localization;
  const v2Thresholds = metricsData.v2_unified_thresholds;

  const auc = tm.metrics?.roc_auc;
  const aucCI = tm.bootstrap_95_ci?.auc;
  const recall = tm.metrics?.sensitivity_recall;
  const recallCI = tm.bootstrap_95_ci?.recall;
  const spec = tm.metrics?.specificity;
  const specCI = tm.bootstrap_95_ci?.specificity;
  const f1 = tm.metrics?.f1_score;
  const f1CI = tm.bootstrap_95_ci?.f1;

  const operatingCutoff = tm.operating_threshold;
  const tn = cm.true_negatives;
  const fp = cm.false_positives;
  const fn = cm.false_negatives;
  const tp = cm.true_positives;

  const bac = subtype?.BACTERIA;
  const vir = subtype?.VIRUS;
  const norm = subtype?.NORMAL;

  return (
    <Box sx={{ maxWidth: 1280, mx: 'auto', p: { xs: 2, md: 3 } }}>
      <DisclaimerBanner />

      {/* Header */}
      <Box sx={{ mb: 4 }}>
        <Typography variant="h4" sx={{ fontWeight: 800, mb: 1 }}>
          Clinical Test Verification &amp; Architecture Benchmarks
        </Typography>
        <Typography variant="body1" color="text.secondary">
          All values loaded strictly from <code>results/*.json</code>, <code>results/comparison.csv</code>, and{' '}
          <code>results/test_predictions.csv</code> via <code>GET /metrics</code>. Evaluated strictly once on the
          held-out test cohort ({tm.test_samples_count ?? 'N/A'} images, {tm.test_unique_patients_count ?? 'N/A'} unique
          pediatric patients).
        </Typography>
      </Box>

      {/* 4 Primary Metric Cards */}
      <Grid container spacing={2.5} sx={{ mb: 4 }}>
        <Grid item xs={12} sm={6} md={3}>
          <Card sx={{ p: 2.5, borderTop: '4px solid #1976D2' }}>
            <Typography variant="caption" sx={{ fontWeight: 700, color: 'text.secondary', textTransform: 'uppercase' }}>
              ROC AUC
            </Typography>
            <Typography variant="h4" sx={{ fontWeight: 800, my: 0.5, color: 'primary.main' }}>
              {fmtNum(auc, 4)}
            </Typography>
            <Typography variant="caption" sx={{ color: 'text.secondary', display: 'block' }}>
              95% CI: [{fmtNum(aucCI?.ci_95_lower, 4)}, {fmtNum(aucCI?.ci_95_upper, 4)}]
            </Typography>
          </Card>
        </Grid>

        <Grid item xs={12} sm={6} md={3}>
          <Card sx={{ p: 2.5, borderTop: '4px solid #2E7D32' }}>
            <Typography variant="caption" sx={{ fontWeight: 700, color: 'text.secondary', textTransform: 'uppercase' }}>
              Sensitivity (Recall)
            </Typography>
            <Typography variant="h4" sx={{ fontWeight: 800, my: 0.5, color: '#2E7D32' }}>
              {fmtPct(recall, 2)}
            </Typography>
            <Typography variant="caption" sx={{ color: 'text.secondary', display: 'block' }}>
              95% CI: [{fmtPct(recallCI?.ci_95_lower, 2)}, {fmtPct(recallCI?.ci_95_upper, 2)}]
            </Typography>
          </Card>
        </Grid>

        <Grid item xs={12} sm={6} md={3}>
          <Card sx={{ p: 2.5, borderTop: '4px solid #0288D1' }}>
            <Typography variant="caption" sx={{ fontWeight: 700, color: 'text.secondary', textTransform: 'uppercase' }}>
              Specificity
            </Typography>
            <Typography variant="h4" sx={{ fontWeight: 800, my: 0.5, color: '#0288D1' }}>
              {fmtPct(spec, 2)}
            </Typography>
            <Typography variant="caption" sx={{ color: 'text.secondary', display: 'block' }}>
              95% CI: [{fmtPct(specCI?.ci_95_lower, 2)}, {fmtPct(specCI?.ci_95_upper, 2)}]
            </Typography>
          </Card>
        </Grid>

        <Grid item xs={12} sm={6} md={3}>
          <Card sx={{ p: 2.5, borderTop: '4px solid #7B1FA2' }}>
            <Typography variant="caption" sx={{ fontWeight: 700, color: 'text.secondary', textTransform: 'uppercase' }}>
              F1-Score
            </Typography>
            <Typography variant="h4" sx={{ fontWeight: 800, my: 0.5, color: '#7B1FA2' }}>
              {fmtPct(f1, 2)}
            </Typography>
            <Typography variant="caption" sx={{ color: 'text.secondary', display: 'block' }}>
              95% CI: [{fmtPct(f1CI?.ci_95_lower, 2)}, {fmtPct(f1CI?.ci_95_upper, 2)}]
            </Typography>
          </Card>
        </Grid>
      </Grid>

      {/* Row 2: Confusion Matrix & Subtype Breakdown */}
      <Grid container spacing={3} sx={{ mb: 4 }}>
        <Grid item xs={12} md={6}>
          <Card sx={{ p: 3, height: '100%' }}>
            <Typography variant="h6" sx={{ fontWeight: 700, mb: 1 }}>
              Confusion Matrix at Operating Cutoff ({fmtNum(operatingCutoff, 4)})
            </Typography>
            <Typography variant="body2" color="text.secondary" sx={{ mb: 2.5 }}>
              Derived from one single saved probability array on test cohort ({tm.test_pneumonia_cases ?? 'N/A'}{' '}
              Pneumonia / {tm.test_normal_cases ?? 'N/A'} Normal).
            </Typography>

            <Grid container spacing={1.5} sx={{ textAlign: 'center' }}>
              <Grid item xs={6}>
                <Paper elevation={0} sx={{ p: 2, borderRadius: 2, backgroundColor: (t) => t.palette.mode === 'light' ? '#E8F5E9' : '#14381E' }}>
                  <Typography variant="caption" sx={{ fontWeight: 700, color: '#2E7D32' }}>TRUE NEGATIVES (TN)</Typography>
                  <Typography variant="h5" sx={{ fontWeight: 800, my: 0.5, color: '#2E7D32' }}>{tn ?? 'N/A'}</Typography>
                  <Typography variant="caption" color="text.secondary">Correctly Triaged Normal</Typography>
                </Paper>
              </Grid>
              <Grid item xs={6}>
                <Paper elevation={0} sx={{ p: 2, borderRadius: 2, backgroundColor: (t) => t.palette.mode === 'light' ? '#FFEBEE' : '#3F1A1D' }}>
                  <Typography variant="caption" sx={{ fontWeight: 700, color: '#D32F2F' }}>FALSE POSITIVES (FP)</Typography>
                  <Typography variant="h5" sx={{ fontWeight: 800, my: 0.5, color: '#D32F2F' }}>{fp ?? 'N/A'}</Typography>
                  <Typography variant="caption" color="text.secondary">Normal Flagged Elevated</Typography>
                </Paper>
              </Grid>
              <Grid item xs={6}>
                <Paper elevation={0} sx={{ p: 2, borderRadius: 2, backgroundColor: (t) => t.palette.mode === 'light' ? '#FFF8E1' : '#3E3215' }}>
                  <Typography variant="caption" sx={{ fontWeight: 700, color: '#F57F17' }}>FALSE NEGATIVES (FN)</Typography>
                  <Typography variant="h5" sx={{ fontWeight: 800, my: 0.5, color: '#F57F17' }}>{fn ?? 'N/A'}</Typography>
                  <Typography variant="caption" color="text.secondary">Pneumonia Triaged Low</Typography>
                </Paper>
              </Grid>
              <Grid item xs={6}>
                <Paper elevation={0} sx={{ p: 2, borderRadius: 2, backgroundColor: (t) => t.palette.mode === 'light' ? '#E3F2FD' : '#132C45' }}>
                  <Typography variant="caption" sx={{ fontWeight: 700, color: '#1565C0' }}>TRUE POSITIVES (TP)</Typography>
                  <Typography variant="h5" sx={{ fontWeight: 800, my: 0.5, color: '#1565C0' }}>{tp ?? 'N/A'}</Typography>
                  <Typography variant="caption" color="text.secondary">Correctly Triaged Pneumonia</Typography>
                </Paper>
              </Grid>
            </Grid>
          </Card>
        </Grid>

        <Grid item xs={12} md={6}>
          <Card sx={{ p: 3, height: '100%' }}>
            <Typography variant="h6" sx={{ fontWeight: 700, mb: 1 }}>
              Etiological Subtype Breakdown
            </Typography>
            <Typography variant="body2" color="text.secondary" sx={{ mb: 2.5 }}>
              Computed directly from <code>results/test_predictions.csv</code> at operating cutoff{' '}
              <code>{fmtNum(subtype?.operating_threshold ?? operatingCutoff, 4)}</code>.
            </Typography>

            <Stack spacing={2}>
              <Paper variant="outlined" sx={{ p: 2, borderRadius: 2.5 }}>
                <Stack direction="row" justifyContent="space-between" alignItems="center">
                  <Box>
                    <Typography variant="subtitle2" sx={{ fontWeight: 700 }}>
                      Bacterial Pneumonia
                    </Typography>
                    <Typography variant="caption" color="text.secondary">
                      Focal lobar consolidation pattern ({bac ? `${bac.correct}/${bac.total}` : 'N/A'})
                    </Typography>
                  </Box>
                  <Chip
                    label={bac ? `${bac.recall_pct.toFixed(2)}% Recall` : 'N/A'}
                    color="success"
                    size="small"
                    sx={{ fontWeight: 700 }}
                  />
                </Stack>
              </Paper>

              <Paper variant="outlined" sx={{ p: 2, borderRadius: 2.5 }}>
                <Stack direction="row" justifyContent="space-between" alignItems="center">
                  <Box>
                    <Typography variant="subtitle2" sx={{ fontWeight: 700 }}>
                      Viral Pneumonia
                    </Typography>
                    <Typography variant="caption" color="text.secondary">
                      Diffuse interstitial / bronchopneumonia pattern ({vir ? `${vir.correct}/${vir.total}` : 'N/A'})
                    </Typography>
                  </Box>
                  <Chip
                    label={vir ? `${vir.recall_pct.toFixed(2)}% Recall` : 'N/A'}
                    color="primary"
                    size="small"
                    sx={{ fontWeight: 700 }}
                  />
                </Stack>
              </Paper>

              <Paper variant="outlined" sx={{ p: 2, borderRadius: 2.5 }}>
                <Stack direction="row" justifyContent="space-between" alignItems="center">
                  <Box>
                    <Typography variant="subtitle2" sx={{ fontWeight: 700 }}>
                      Normal Control (Specificity)
                    </Typography>
                    <Typography variant="caption" color="text.secondary">
                      Clear lung fields, non-pathological ({norm ? `${norm.correct}/${norm.total}` : 'N/A'})
                    </Typography>
                  </Box>
                  <Chip
                    label={norm ? `${norm.specificity_pct.toFixed(2)}% Specificity` : 'N/A'}
                    color="info"
                    size="small"
                    sx={{ fontWeight: 700 }}
                  />
                </Stack>
              </Paper>
            </Stack>
          </Card>
        </Grid>
      </Grid>

      {/* Row 3: Model Comparison Table */}
      <Card sx={{ p: 3, mb: 4 }}>
        <Typography variant="h6" sx={{ fontWeight: 700, mb: 1 }}>
          Architectural Model Comparison (Same Split &amp; Seed)
        </Typography>
        <Typography variant="body2" color="text.secondary" sx={{ mb: 2.5 }}>
          Loaded from <code>results/comparison.csv</code>: DenseNet-121 compared with Custom Small CNN, EfficientNet-B0, and ResNet-50.
        </Typography>

        <TableContainer component={Paper} elevation={0} sx={{ border: '1px solid', borderColor: 'divider', borderRadius: 2 }}>
          <Table size="small">
            <TableHead sx={{ backgroundColor: (t) => t.palette.mode === 'light' ? '#F1F5F9' : '#1E293B' }}>
              <TableRow>
                <TableCell sx={{ fontWeight: 700 }}>Model</TableCell>
                <TableCell sx={{ fontWeight: 700 }}>Parameters</TableCell>
                <TableCell sx={{ fontWeight: 700 }}>CPU Latency</TableCell>
                <TableCell sx={{ fontWeight: 700 }}>Operating Cutoff</TableCell>
                <TableCell sx={{ fontWeight: 700 }}>Test AUC [95% CI]</TableCell>
                <TableCell sx={{ fontWeight: 700 }}>Recall [95% CI]</TableCell>
                <TableCell sx={{ fontWeight: 700 }}>Specificity [95% CI]</TableCell>
              </TableRow>
            </TableHead>
            <TableBody>
              {comparison.length > 0 ? (
                comparison.map((row: any) => (
                  <TableRow key={row.Model} hover>
                    <TableCell sx={{ fontWeight: 600 }}>{row.Model}</TableCell>
                    <TableCell>
                      {typeof row.Parameters === 'number' ? `${(row.Parameters / 1e6).toFixed(2)}M` : 'N/A'}
                    </TableCell>
                    <TableCell>{fmtNum(row.CPU_Latency_ms, 1)} ms</TableCell>
                    <TableCell>{fmtNum(row.Operating_Cutoff, 4)}</TableCell>
                    <TableCell>{fmtNum(row.Test_AUC, 4)} <small>{row.AUC_95_CI}</small></TableCell>
                    <TableCell>{fmtPct(row.Test_Recall, 1)} <small>{row.Recall_95_CI}</small></TableCell>
                    <TableCell>{fmtPct(row.Test_Specificity, 1)} <small>{row.Specificity_95_CI}</small></TableCell>
                  </TableRow>
                ))
              ) : (
                <TableRow>
                  <TableCell colSpan={7} align="center" sx={{ py: 3 }}>
                    No model comparison data returned by backend.
                  </TableCell>
                </TableRow>
              )}
            </TableBody>
          </Table>
        </TableContainer>
      </Card>

      {/* Row 4: Spatial Shortcut Audit Table */}
      {shortcutAudit.length > 0 && (
        <Card sx={{ p: 3, mb: 4 }}>
          <Typography variant="h6" sx={{ fontWeight: 700, mb: 1 }}>
            Spatial Shortcut Audit (Test Split)
          </Typography>
          <Typography variant="body2" color="text.secondary" sx={{ mb: 2.5 }}>
            Loaded from <code>results/shortcut_audit.json</code>: statistical baselines vs. masked DenseNet-121 runs.
          </Typography>

          <TableContainer component={Paper} elevation={0} sx={{ border: '1px solid', borderColor: 'divider', borderRadius: 2 }}>
            <Table size="small">
              <TableHead sx={{ backgroundColor: (t) => t.palette.mode === 'light' ? '#F1F5F9' : '#1E293B' }}>
                <TableRow>
                  <TableCell sx={{ fontWeight: 700 }}>Model</TableCell>
                  <TableCell sx={{ fontWeight: 700 }}>Input Region</TableCell>
                  <TableCell sx={{ fontWeight: 700 }}>Cutoff</TableCell>
                  <TableCell sx={{ fontWeight: 700 }}>Test ROC AUC [95% CI]</TableCell>
                  <TableCell sx={{ fontWeight: 700 }}>Recall</TableCell>
                  <TableCell sx={{ fontWeight: 700 }}>Specificity</TableCell>
                  <TableCell sx={{ fontWeight: 700 }}>Status</TableCell>
                </TableRow>
              </TableHead>
              <TableBody>
                {shortcutAudit.map((entry: any) => (
                  <TableRow key={entry.model_name} hover>
                    <TableCell sx={{ fontWeight: 600 }}>{entry.model_name}</TableCell>
                    <TableCell>{entry.input_region}</TableCell>
                    <TableCell>{fmtNum(entry.operating_threshold, 4)}</TableCell>
                    <TableCell>
                      {fmtNum(entry.test_roc_auc, 4)}{' '}
                      {entry.test_roc_auc_ci_95 ? <small>{fmtCiPair(entry.test_roc_auc_ci_95)}</small> : null}
                    </TableCell>
                    <TableCell>{fmtPct(entry.sensitivity_recall, 2)}</TableCell>
                    <TableCell>{fmtPct(entry.specificity, 2)}</TableCell>
                    <TableCell>{entry.status}</TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </TableContainer>
        </Card>
      )}

      {/* Row 5: EfficientNet-B0 Ablation Study */}
      {ablations.length > 0 && (
        <Card sx={{ p: 3, mb: 4 }}>
          <Typography variant="h6" sx={{ fontWeight: 700, mb: 1 }}>
            EfficientNet-B0 Single-Factor Ablation Study
          </Typography>
          <Typography variant="body2" color="text.secondary" sx={{ mb: 2.5 }}>
            Loaded from <code>results/ablations/ablation_summary.json</code>: isolating Loss Function and CLAHE preprocessing.
          </Typography>

          <TableContainer component={Paper} elevation={0} sx={{ border: '1px solid', borderColor: 'divider', borderRadius: 2 }}>
            <Table size="small">
              <TableHead sx={{ backgroundColor: (t) => t.palette.mode === 'light' ? '#F1F5F9' : '#1E293B' }}>
                <TableRow>
                  <TableCell sx={{ fontWeight: 700 }}>Variant</TableCell>
                  <TableCell sx={{ fontWeight: 700 }}>Loss Function</TableCell>
                  <TableCell sx={{ fontWeight: 700 }}>CLAHE</TableCell>
                  <TableCell sx={{ fontWeight: 700 }}>Val Cutoff</TableCell>
                  <TableCell sx={{ fontWeight: 700 }}>Test AUC [95% CI]</TableCell>
                  <TableCell sx={{ fontWeight: 700 }}>Recall</TableCell>
                  <TableCell sx={{ fontWeight: 700 }}>Specificity</TableCell>
                  <TableCell sx={{ fontWeight: 700 }}>F1-Score</TableCell>
                </TableRow>
              </TableHead>
              <TableBody>
                {ablations.map((row: any) => (
                  <TableRow key={row.Variant} hover>
                    <TableCell sx={{ fontWeight: 600 }}>{row.Variant}</TableCell>
                    <TableCell>{row.Loss_Function}</TableCell>
                    <TableCell>{row.CLAHE}</TableCell>
                    <TableCell>{fmtNum(row.Operating_Cutoff, 4)}</TableCell>
                    <TableCell>{fmtNum(row.Test_AUC, 4)} <small>{row.AUC_95_CI}</small></TableCell>
                    <TableCell>{fmtPct(row.Test_Recall, 2)}</TableCell>
                    <TableCell>{fmtPct(row.Test_Specificity, 2)}</TableCell>
                    <TableCell>{fmtPct(row.Test_F1, 2)}</TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </TableContainer>
        </Card>
      )}

      {/* Row 6: Cross-Age Generalization & V2 Benchmarks */}
      {(v2Comparisons.length > 0 || v2Gradcam || v2Thresholds) && (
        <Box sx={{ mt: 4 }}>
          <Typography variant="h5" sx={{ fontWeight: 800, mb: 0.5 }}>
            Cross-Age Generalization &amp; V2 Benchmarks
          </Typography>
          <Typography variant="body2" color="text.secondary" sx={{ mb: 3 }}>
            Loaded strictly from <code>results/v2/*.json</code> via <code>GET /metrics</code>. Model output, requires radiologist review.
          </Typography>

          {/* Cross-Age Domain Shift vs Unified Dual-Cohort Table */}
          {v2Comparisons.length > 0 && (
            <Card sx={{ p: 3, mb: 4, border: '1px solid', borderColor: 'divider' }}>
              <Stack
                direction={{ xs: 'column', md: 'row' }}
                justifyContent="space-between"
                alignItems={{ xs: 'flex-start', md: 'center' }}
                spacing={1.5}
                sx={{ mb: 2 }}
              >
                <Box>
                  <Typography variant="h6" sx={{ fontWeight: 700 }}>
                    V1 Zero-Shot Adult Domain Shift vs. V2 Unified Dual-Cohort DenseNet-121
                  </Typography>
                  <Typography variant="body2" color="text.secondary">
                    Comparing V1 Pediatric-Only vs. V2 Unified DenseNet-121 across Kermany Pediatric &amp; RSNA Adult (&ge;18y) test cohorts.
                  </Typography>
                </Box>
                {v2Deltas && (
                  <Stack direction="row" spacing={1} flexWrap="wrap" useFlexGap>
                    <Chip
                      size="small"
                      color="success"
                      label={`Adult AUC Gain: +${fmtNum(v2Deltas.adult_test_auc_gain, 4)}`}
                      sx={{ fontWeight: 700 }}
                    />
                    <Chip
                      size="small"
                      color="primary"
                      label={`Adult Spec Gain: +${fmtPct(v2Deltas.adult_test_specificity_gain_at_t_high, 2)}`}
                      sx={{ fontWeight: 700 }}
                    />
                  </Stack>
                )}
              </Stack>

              <TableContainer component={Paper} elevation={0} sx={{ border: '1px solid', borderColor: 'divider', borderRadius: 2 }}>
                <Table size="small">
                  <TableHead sx={{ backgroundColor: (t) => (t.palette.mode === 'light' ? '#F1F5F9' : '#1E293B') }}>
                    <TableRow>
                      <TableCell sx={{ fontWeight: 700 }}>Model</TableCell>
                      <TableCell sx={{ fontWeight: 700 }}>Test Cohort</TableCell>
                      <TableCell sx={{ fontWeight: 700 }}>Evaluation Mode</TableCell>
                      <TableCell sx={{ fontWeight: 700 }}>N (Patients)</TableCell>
                      <TableCell sx={{ fontWeight: 700 }}>Cutoff / Band</TableCell>
                      <TableCell sx={{ fontWeight: 700 }}>ROC-AUC [95% CI]</TableCell>
                      <TableCell sx={{ fontWeight: 700 }}>Recall [95% CI]</TableCell>
                      <TableCell sx={{ fontWeight: 700 }}>Specificity [95% CI]</TableCell>
                    </TableRow>
                  </TableHead>
                  <TableBody>
                    {v2Comparisons.map((row: any, idx: number) => (
                      <TableRow key={`${row.model}-${row.test_cohort}-${idx}`} hover>
                        <TableCell sx={{ fontWeight: 600 }}>{row.model}</TableCell>
                        <TableCell>{row.test_cohort}</TableCell>
                        <TableCell>{row.evaluation_mode}</TableCell>
                        <TableCell>
                          {row.samples_count} ({row.unique_patients_count})
                        </TableCell>
                        <TableCell sx={{ fontVariantNumeric: 'tabular-nums' }}>
                          {row.band_empty
                            ? fmtNum(row.operating_cutoff, 4)
                            : `${fmtNum(row.t_low, 4)}–${fmtNum(row.t_high, 4)}`}
                        </TableCell>
                        <TableCell sx={{ fontVariantNumeric: 'tabular-nums', fontWeight: 600 }}>
                          {fmtNum(row.roc_auc, 4)} <small>{fmtCiPair(row.roc_auc_95_ci)}</small>
                        </TableCell>
                        <TableCell sx={{ fontVariantNumeric: 'tabular-nums' }}>
                          {fmtPct(row.sensitivity_recall, 2)} <small>{fmtCiPair(row.recall_95_ci)}</small>
                        </TableCell>
                        <TableCell sx={{ fontVariantNumeric: 'tabular-nums' }}>
                          {fmtPct(row.specificity, 2)} <small>{fmtCiPair(row.specificity_95_ci)}</small>
                        </TableCell>
                      </TableRow>
                    ))}
                  </TableBody>
                </Table>
              </TableContainer>
            </Card>
          )}

          {/* Quantitative Grad-CAM++ Localization + Cohort Threshold Cards */}
          <Grid container spacing={3}>
            {v2Gradcam && (
              <Grid item xs={12} md={7}>
                <Card sx={{ p: 3, height: '100%', border: '1px solid', borderColor: 'divider' }}>
                  <Typography variant="h6" sx={{ fontWeight: 700, mb: 0.5 }}>
                    Quantitative Grad-CAM++ Localization Benchmark
                  </Typography>
                  <Typography variant="body2" color="text.secondary" sx={{ mb: 2.5 }}>
                    Evaluated across {v2Gradcam.positive_bbox_cases_evaluated ?? 'N/A'} positive adult test radiographs (
                    {v2Gradcam.total_ground_truth_boxes ?? 'N/A'} radiologist bounding boxes) in{' '}
                    <code>results/v2/gradcam_localization_metrics.json</code>.
                  </Typography>

                  <Grid container spacing={2}>
                    <Grid item xs={12} sm={4}>
                      <Paper variant="outlined" sx={{ p: 2, borderRadius: 2, height: '100%' }}>
                        <Typography variant="caption" color="text.secondary" sx={{ fontWeight: 700, textTransform: 'uppercase' }}>
                          Pointing Game (Strict)
                        </Typography>
                        <Typography variant="h5" sx={{ fontWeight: 800, color: 'primary.main', my: 0.5 }}>
                          {fmtNum(v2Gradcam.v2_unified_dual_cohort?.pointing_game_accuracy_strict_pct, 2)}%
                        </Typography>
                        <Typography variant="caption" color="text.secondary" sx={{ display: 'block' }}>
                          V1 Zero-Shot: {fmtNum(v2Gradcam.v1_pediatric_zeroshot?.pointing_game_accuracy_strict_pct, 2)}%
                        </Typography>
                        <Typography variant="caption" sx={{ color: 'success.main', fontWeight: 700 }}>
                          +{fmtNum(v2Gradcam.localization_deltas?.pointing_game_strict_gain_pct, 2)}% gain
                        </Typography>
                      </Paper>
                    </Grid>

                    <Grid item xs={12} sm={4}>
                      <Paper variant="outlined" sx={{ p: 2, borderRadius: 2, height: '100%' }}>
                        <Typography variant="caption" color="text.secondary" sx={{ fontWeight: 700, textTransform: 'uppercase' }}>
                          Pointing Game (15px Tol.)
                        </Typography>
                        <Typography variant="h5" sx={{ fontWeight: 800, color: 'primary.main', my: 0.5 }}>
                          {fmtNum(v2Gradcam.v2_unified_dual_cohort?.pointing_game_accuracy_15px_pct, 2)}%
                        </Typography>
                        <Typography variant="caption" color="text.secondary" sx={{ display: 'block' }}>
                          V1 Zero-Shot: {fmtNum(v2Gradcam.v1_pediatric_zeroshot?.pointing_game_accuracy_15px_pct, 2)}%
                        </Typography>
                        <Typography variant="caption" sx={{ color: 'success.main', fontWeight: 700 }}>
                          +{fmtNum(v2Gradcam.localization_deltas?.pointing_game_15px_gain_pct, 2)}% gain
                        </Typography>
                      </Paper>
                    </Grid>

                    <Grid item xs={12} sm={4}>
                      <Paper variant="outlined" sx={{ p: 2, borderRadius: 2, height: '100%' }}>
                        <Typography variant="caption" color="text.secondary" sx={{ fontWeight: 700, textTransform: 'uppercase' }}>
                          Mean Heatmap IoU (50% Peak)
                        </Typography>
                        <Typography variant="h5" sx={{ fontWeight: 800, color: 'primary.main', my: 0.5 }}>
                          {fmtNum(v2Gradcam.v2_unified_dual_cohort?.mean_iou_at_0_50, 4)}
                        </Typography>
                        <Typography variant="caption" color="text.secondary" sx={{ display: 'block' }}>
                          V1 Zero-Shot: {fmtNum(v2Gradcam.v1_pediatric_zeroshot?.mean_iou_at_0_50, 4)}
                        </Typography>
                        <Typography variant="caption" sx={{ color: 'success.main', fontWeight: 700 }}>
                          +{fmtNum(v2Gradcam.localization_deltas?.mean_iou_0_50_gain, 4)} gain
                        </Typography>
                      </Paper>
                    </Grid>
                  </Grid>
                </Card>
              </Grid>
            )}

            {v2Thresholds && (
              <Grid item xs={12} md={5}>
                <Card sx={{ p: 3, height: '100%', border: '1px solid', borderColor: 'divider' }}>
                  <Typography variant="h6" sx={{ fontWeight: 700, mb: 0.5 }}>
                    Cohort-Calibrated Operating Thresholds
                  </Typography>
                  <Typography variant="body2" color="text.secondary" sx={{ mb: 2 }}>
                    Loaded from <code>results/v2/unified_thresholds.json</code> ({v2Thresholds.val_samples_count} validation scans).
                  </Typography>

                  <Stack spacing={1.5}>
                    <Paper variant="outlined" sx={{ p: 1.5, borderRadius: 2 }}>
                      <Stack direction="row" justifyContent="space-between" alignItems="center">
                        <Box>
                          <Typography variant="subtitle2" sx={{ fontWeight: 700 }}>
                            Adult Cohort (&ge;18y)
                          </Typography>
                          <Typography variant="caption" color="text.secondary">
                            Val AUC: {fmtNum(v2Thresholds.cohorts?.adult?.val_roc_auc, 4)} &bull; Band active
                          </Typography>
                        </Box>
                        <Chip
                          size="small"
                          label={`T_low ${fmtNum(v2Thresholds.cohorts?.adult?.t_low, 4)} / T_high ${fmtNum(v2Thresholds.cohorts?.adult?.t_high, 4)}`}
                          sx={{ fontWeight: 600 }}
                        />
                      </Stack>
                    </Paper>

                    <Paper variant="outlined" sx={{ p: 1.5, borderRadius: 2 }}>
                      <Stack direction="row" justifyContent="space-between" alignItems="center">
                        <Box>
                          <Typography variant="subtitle2" sx={{ fontWeight: 700 }}>
                            Pediatric Cohort (&lt;18y)
                          </Typography>
                          <Typography variant="caption" color="text.secondary">
                            Val AUC: {fmtNum(v2Thresholds.cohorts?.pediatric?.val_roc_auc, 4)} &bull; Single cutoff
                          </Typography>
                        </Box>
                        <Chip
                          size="small"
                          label={`Cutoff ${fmtNum(v2Thresholds.cohorts?.pediatric?.t_high, 4)}`}
                          sx={{ fontWeight: 600 }}
                        />
                      </Stack>
                    </Paper>

                    <Paper variant="outlined" sx={{ p: 1.5, borderRadius: 2 }}>
                      <Stack direction="row" justifyContent="space-between" alignItems="center">
                        <Box>
                          <Typography variant="subtitle2" sx={{ fontWeight: 700 }}>
                            Unified Overall Default
                          </Typography>
                          <Typography variant="caption" color="text.secondary">
                            Val AUC: {fmtNum(v2Thresholds.val_roc_auc, 4)} &bull; Unknown-age default
                          </Typography>
                        </Box>
                        <Chip
                          size="small"
                          label={`T_low ${fmtNum(v2Thresholds.t_low, 4)} / T_high ${fmtNum(v2Thresholds.t_high, 4)}`}
                          sx={{ fontWeight: 600 }}
                        />
                      </Stack>
                    </Paper>
                  </Stack>
                </Card>
              </Grid>
            )}
          </Grid>
        </Box>
      )}
    </Box>
  );
};
