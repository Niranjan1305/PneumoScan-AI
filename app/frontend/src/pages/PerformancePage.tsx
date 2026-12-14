import React, { useEffect, useState } from 'react';
import {
  Activity,
  Cpu,
  Crosshair,
  Gauge,
  Globe2,
  Scale,
  ShieldAlert,
} from 'lucide-react';

type BenchmarkTab = 'calibration' | 'cohorts' | 'nih' | 'runtime';

const fmtNum = (val: number | null | undefined, digits = 4): string =>
  typeof val === 'number' && !Number.isNaN(val) ? val.toFixed(digits) : 'N/A';

const fmtPct = (val: number | null | undefined, digits = 1): string =>
  typeof val === 'number' && !Number.isNaN(val) ? `${(val * 100).toFixed(digits)}%` : 'N/A';

const fmtCiPair = (ci: [number, number] | null | undefined, digits = 4): string =>
  Array.isArray(ci) && ci.length === 2 && typeof ci[0] === 'number' && typeof ci[1] === 'number'
    ? `[${ci[0].toFixed(digits)}, ${ci[1].toFixed(digits)}]`
    : 'N/A';

export const PerformancePage: React.FC = () => {
  const [metrics, setMetrics] = useState<any>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [err, setErr] = useState<string | null>(null);
  const [subTab, setSubTab] = useState<BenchmarkTab>('calibration');

  useEffect(() => {
    fetch('/metrics')
      .then((res) => {
        if (!res.ok) throw new Error(`Backend returned status ${res.status}`);
        return res.json();
      })
      .then((data) => {
        setMetrics(data);
        setLoading(false);
      })
      .catch((e) => {
        setErr(e?.message || 'Unable to load verified metrics from backend');
        setLoading(false);
      });
  }, []);

  if (loading) {
    return (
      <div className="panel" style={{ padding: 48, textAlign: 'center' }}>
        <div className="skeleton-pulse" style={{ fontSize: '0.9rem', color: 'var(--text-secondary)' }}>
          Loading verified evaluation telemetry from <code className="mono">GET /metrics</code>...
        </div>
      </div>
    );
  }

  if (err || !metrics?.test_metrics || !metrics?.confusion_matrix) {
    return (
      <div className="alert-banner error">
        <ShieldAlert size={16} strokeWidth={2} />
        <div>
          <strong>Unable to load verified metrics from backend.</strong>{' '}
          {err ? `(${err})` : 'Missing required JSON artifacts from /metrics.'}
        </div>
      </div>
    );
  }

  const tm = metrics.test_metrics;
  const cm = metrics.confusion_matrix;
  const comparison = Array.isArray(metrics.comparison) ? metrics.comparison : [];
  const subtype = metrics.subtype_breakdown;
  const shortcutAudit = metrics.shortcut_audit?.models ? Object.values(metrics.shortcut_audit.models) : [];
  const ablations = Array.isArray(metrics.ablation_summary?.variants) ? metrics.ablation_summary.variants : [];

  const v2Domain = metrics.v2_domain_shift;
  const v2Comparisons = Array.isArray(v2Domain?.comparisons) ? v2Domain.comparisons : [];
  const v2Deltas = v2Domain?.measured_deltas;
  const v2Gradcam = metrics.v2_gradcam_localization;
  const v2Thresholds = metrics.v2_unified_thresholds;

  const v3Cal = metrics.v3_calibration_fairness;
  const v3Onnx = metrics.v3_onnx_benchmark;
  const v3Nih = metrics.v3_nih_confounders;

  const v2Combined = v2Comparisons.find((r: any) => String(r.test_cohort).startsWith('Combined'));
  const calCombined = v3Cal?.calibration_evaluation_test?.combined_test_cohort_temp;
  const onnxDense = v3Onnx?.by_model?.densenet_unified?.onnx_fp32;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
      {/* Executive Header & Tab Bar */}
      <div className="panel">
        <div className="panel-body" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 12 }}>
          <div>
            <h1 style={{ margin: 0, fontSize: '1.15rem', fontWeight: 700, letterSpacing: '-0.02em' }}>
              Clinical Verification &amp; Benchmark Telemetry
            </h1>
            <div style={{ fontSize: '0.78rem', color: 'var(--text-secondary)', marginTop: 3 }}>
              All metrics loaded dynamically from <code className="mono">/metrics</code> (<code className="mono">results/*.json</code>,{' '}
              <code className="mono">results/v2/</code>, <code className="mono">results/v3/</code>) · Model output, requires radiologist review.
            </div>
          </div>

          <div className="segmented" role="tablist" aria-label="Benchmark sections">
            <button
              type="button"
              className={`seg-btn ${subTab === 'calibration' ? 'active' : ''}`}
              onClick={() => setSubTab('calibration')}
            >
              <Scale size={14} strokeWidth={1.75} />
              <span>Calibration &amp; Fairness</span>
            </button>
            <button
              type="button"
              className={`seg-btn ${subTab === 'cohorts' ? 'active' : ''}`}
              onClick={() => setSubTab('cohorts')}
            >
              <Crosshair size={14} strokeWidth={1.75} />
              <span>Cohorts &amp; Localization</span>
            </button>
            <button
              type="button"
              className={`seg-btn ${subTab === 'nih' ? 'active' : ''}`}
              onClick={() => setSubTab('nih')}
            >
              <Globe2 size={14} strokeWidth={1.75} />
              <span>External NIH Audit</span>
            </button>
            <button
              type="button"
              className={`seg-btn ${subTab === 'runtime' ? 'active' : ''}`}
              onClick={() => setSubTab('runtime')}
            >
              <Cpu size={14} strokeWidth={1.75} />
              <span>ONNX &amp; Backbones</span>
            </button>
          </div>
        </div>
      </div>

      {/* Top Executive KPI Strip */}
      <div className="kpi-strip">
        <div className="panel" style={{ padding: '14px 16px' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', color: 'var(--text-muted)', fontSize: '0.72rem', fontWeight: 700, textTransform: 'uppercase' }}>
            <span>Combined Dual-Cohort AUC</span>
            <Activity size={14} strokeWidth={1.75} color="var(--accent)" />
          </div>
          <div className="mono" style={{ fontSize: '1.6rem', fontWeight: 700, marginTop: 6, color: 'var(--accent)' }}>
            {fmtNum(v2Combined?.roc_auc ?? tm.metrics?.roc_auc, 4)}
          </div>
          <div className="mono" style={{ fontSize: '0.72rem', color: 'var(--text-secondary)', marginTop: 3 }}>
            95% CI {v2Combined ? fmtCiPair(v2Combined.roc_auc_95_ci) : 'N/A'} · n={v2Combined?.samples_count ?? tm.test_samples_count}
          </div>
        </div>

        <div className="panel" style={{ padding: '14px 16px' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', color: 'var(--text-muted)', fontSize: '0.72rem', fontWeight: 700, textTransform: 'uppercase' }}>
            <span>Calibrated 15-Bin ECE</span>
            <Scale size={14} strokeWidth={1.75} color="var(--ok)" />
          </div>
          <div className="mono" style={{ fontSize: '1.6rem', fontWeight: 700, marginTop: 6, color: 'var(--ok)' }}>
            {fmtNum(calCombined?.after_calibration?.ece, 4)}
          </div>
          <div className="mono" style={{ fontSize: '0.72rem', color: 'var(--text-secondary)', marginTop: 3 }}>
            Uncalibrated {fmtNum(calCombined?.before_calibration?.ece, 4)} ({fmtNum(calCombined?.ece_delta, 4)})
          </div>
        </div>

        <div className="panel" style={{ padding: '14px 16px' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', color: 'var(--text-muted)', fontSize: '0.72rem', fontWeight: 700, textTransform: 'uppercase' }}>
            <span>Grad-CAM++ Pointing Game</span>
            <Crosshair size={14} strokeWidth={1.75} color="var(--accent)" />
          </div>
          <div className="mono" style={{ fontSize: '1.6rem', fontWeight: 700, marginTop: 6 }}>
            {fmtNum(v2Gradcam?.v2_unified_dual_cohort?.pointing_game_accuracy_strict_pct, 2)}%
          </div>
          <div className="mono" style={{ fontSize: '0.72rem', color: 'var(--text-secondary)', marginTop: 3 }}>
            15px Tol: {fmtNum(v2Gradcam?.v2_unified_dual_cohort?.pointing_game_accuracy_15px_pct, 2)}% · n={v2Gradcam?.positive_bbox_cases_evaluated ?? 'N/A'} boxes
          </div>
        </div>

        <div className="panel" style={{ padding: '14px 16px' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', color: 'var(--text-muted)', fontSize: '0.72rem', fontWeight: 700, textTransform: 'uppercase' }}>
            <span>ONNX FP32 Single P50</span>
            <Gauge size={14} strokeWidth={1.75} color="var(--ok)" />
          </div>
          <div className="mono" style={{ fontSize: '1.6rem', fontWeight: 700, marginTop: 6 }}>
            {fmtNum(onnxDense?.single_scan_p50_ms, 2)} ms
          </div>
          <div className="mono" style={{ fontSize: '0.72rem', color: 'var(--text-secondary)', marginTop: 3 }}>
            {fmtNum(onnxDense?.speedup_vs_pytorch_fp32, 2)}x speedup · Max drift {fmtNum(onnxDense?.max_abs_prob_drift, 6)}
          </div>
        </div>
      </div>

      {/* TAB 1: CALIBRATION & SUBGROUP FAIRNESS */}
      {subTab === 'calibration' && v3Cal && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
          <div className="panel">
            <div className="panel-header">
              <div className="panel-title">Temperature Scaling Audit (L-BFGS Fitted on Val Split Only)</div>
              <span className="chip accent mono">
                T_adult={fmtNum(v3Cal.temperatures_fitted_on_val?.adult, 4)} · T_ped={fmtNum(v3Cal.temperatures_fitted_on_val?.pediatric, 4)} · T_all={fmtNum(v3Cal.temperatures_fitted_on_val?.overall, 4)}
              </span>
            </div>
            <div className="panel-body">
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))', gap: 12 }}>
                {[
                  v3Cal.calibration_evaluation_test?.combined_test_cohort_temp,
                  v3Cal.calibration_evaluation_test?.adult_test,
                  v3Cal.calibration_evaluation_test?.pediatric_test,
                ]
                  .filter(Boolean)
                  .map((entry: any) => (
                    <div
                      key={entry.cohort}
                      style={{
                        padding: 14,
                        borderRadius: 10,
                        backgroundColor: 'var(--bg-elevated)',
                        border: '1px solid var(--border-subtle)',
                      }}
                    >
                      <div style={{ fontSize: '0.84rem', fontWeight: 700 }}>{entry.cohort}</div>
                      <div className="mono" style={{ fontSize: '0.72rem', color: 'var(--text-muted)', marginTop: 2 }}>
                        n={entry.samples_count} held-out test scans
                      </div>
                      <div className="mono" style={{ fontSize: '1.25rem', fontWeight: 700, color: 'var(--ok)', margin: '10px 0 4px' }}>
                        ECE {fmtNum(entry.before_calibration?.ece, 4)} &rarr; {fmtNum(entry.after_calibration?.ece, 4)}
                      </div>
                      <div className="mono" style={{ fontSize: '0.74rem', color: 'var(--text-secondary)' }}>
                        Brier {fmtNum(entry.before_calibration?.brier_score, 4)} &rarr; {fmtNum(entry.after_calibration?.brier_score, 4)} · NLL{' '}
                        {fmtNum(entry.before_calibration?.nll, 4)} &rarr; {fmtNum(entry.after_calibration?.nll, 4)}
                      </div>
                    </div>
                  ))}
              </div>
            </div>
          </div>

          {v3Cal.subgroup_fairness_adult_test && (
            <div className="panel">
              <div className="panel-header">
                <div className="panel-title">Adult RSNA Test Subgroup Fairness &amp; Acquisition Parity</div>
                <span className="chip mono">
                  Calibrated T_high = {fmtNum(v3Cal.subgroup_fairness_adult_test.operating_threshold_calibrated_t_high, 4)}
                </span>
              </div>
              <div className="panel-body">
                <div className="data-table-wrap">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Axis</th>
                        <th>Subgroup Slice</th>
                        <th>Scans (Pos / Norm)</th>
                        <th>ROC-AUC</th>
                        <th>Recall</th>
                        <th>Specificity</th>
                        <th>FPR</th>
                        <th>15-Bin ECE</th>
                      </tr>
                    </thead>
                    <tbody>
                      {[
                        { axis: 'Projection View', entries: v3Cal.subgroup_fairness_adult_test.projection_view_parity },
                        { axis: 'Patient Sex', entries: v3Cal.subgroup_fairness_adult_test.sex_parity },
                        { axis: 'Adult Age', entries: v3Cal.subgroup_fairness_adult_test.age_bracket_parity },
                      ].flatMap(({ axis, entries }) =>
                        Object.entries(entries || {}).map(([sliceName, m]: [string, any]) => (
                          <tr key={`${axis}-${sliceName}`}>
                            <td style={{ fontWeight: 600 }}>{axis}</td>
                            <td className="mono">{sliceName}</td>
                            <td className="mono">
                              {m.n} ({m.pneumonia_cases}/{m.normal_cases})
                            </td>
                            <td className="mono" style={{ fontWeight: 700 }}>{fmtNum(m.roc_auc, 4)}</td>
                            <td className="mono">{fmtPct(m.recall, 2)}</td>
                            <td className="mono">{fmtPct(m.specificity, 2)}</td>
                            <td className="mono">{fmtPct(m.false_positive_rate, 2)}</td>
                            <td className="mono">{fmtNum(m.ece_15_bins, 4)}</td>
                          </tr>
                        )),
                      )}
                    </tbody>
                  </table>
                </div>

                {v3Cal.subgroup_fairness_adult_test.rsna_detailed_class_breakdown && (
                  <div style={{ marginTop: 14, display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: 10 }}>
                    {Object.entries(v3Cal.subgroup_fairness_adult_test.rsna_detailed_class_breakdown).map(
                      ([cls, info]: [string, any]) => (
                        <div
                          key={cls}
                          style={{
                            padding: 12,
                            borderRadius: 9,
                            backgroundColor: 'var(--bg-subtle)',
                            border: '1px solid var(--border-subtle)',
                          }}
                        >
                          <div style={{ fontSize: '0.78rem', fontWeight: 700 }}>{cls}</div>
                          <div className="mono" style={{ fontSize: '0.72rem', color: 'var(--text-muted)', margin: '3px 0 6px' }}>
                            n={info.n} · Mean Calibrated Prob {fmtPct(info.mean_calibrated_prob, 2)}
                          </div>
                          {info.specificity !== undefined ? (
                            <span className="chip ok mono">
                              Specificity {fmtPct(info.specificity, 2)} (FPR {fmtPct(info.false_positive_rate, 2)})
                            </span>
                          ) : (
                            <span className="chip accent mono">Recall {fmtPct(info.recall, 2)}</span>
                          )}
                        </div>
                      ),
                    )}
                  </div>
                )}
              </div>
            </div>
          )}
        </div>
      )}

      {/* TAB 2: DUAL-COHORT DOMAIN SHIFT & GRAD-CAM++ LOCALIZATION */}
      {subTab === 'cohorts' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
          {v2Comparisons.length > 0 && (
            <div className="panel">
              <div className="panel-header" style={{ flexWrap: 'wrap' }}>
                <div className="panel-title">Cross-Age Domain Shift vs. Unified Dual-Cohort DenseNet-121</div>
                {v2Deltas && (
                  <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                    <span className="chip ok mono">Adult AUC +{fmtNum(v2Deltas.adult_test_auc_gain, 4)}</span>
                    <span className="chip accent mono">Adult Spec +{fmtPct(v2Deltas.adult_test_specificity_gain_at_t_high, 2)}</span>
                  </div>
                )}
              </div>
              <div className="panel-body">
                <div className="data-table-wrap">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Model</th>
                        <th>Test Cohort</th>
                        <th>Evaluation Mode</th>
                        <th>N (Patients)</th>
                        <th>Cutoff / Band</th>
                        <th>ROC-AUC [95% CI]</th>
                        <th>Recall</th>
                        <th>Specificity</th>
                      </tr>
                    </thead>
                    <tbody>
                      {v2Comparisons.map((row: any, i: number) => (
                        <tr key={`${row.model}-${row.test_cohort}-${i}`}>
                          <td style={{ fontWeight: 600 }}>{row.model}</td>
                          <td>{row.test_cohort}</td>
                          <td>{row.evaluation_mode}</td>
                          <td className="mono">
                            {row.samples_count} ({row.unique_patients_count})
                          </td>
                          <td className="mono">
                            {row.band_empty
                              ? fmtNum(row.operating_cutoff, 4)
                              : `${fmtNum(row.t_low, 4)}–${fmtNum(row.t_high, 4)}`}
                          </td>
                          <td className="mono" style={{ fontWeight: 700 }}>
                            {fmtNum(row.roc_auc, 4)} <span style={{ color: 'var(--text-muted)' }}>{fmtCiPair(row.roc_auc_95_ci)}</span>
                          </td>
                          <td className="mono">{fmtPct(row.sensitivity_recall, 2)}</td>
                          <td className="mono">{fmtPct(row.specificity, 2)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          )}

          <div className="split-2">
            {v2Gradcam && (
              <div className="panel">
                <div className="panel-header">
                  <div className="panel-title">Quantitative Grad-CAM++ Localization (RSNA GT Boxes)</div>
                  <span className="chip mono">{v2Gradcam.total_ground_truth_boxes} GT boxes</span>
                </div>
                <div className="panel-body" style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                  <div className="data-table-wrap">
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>Metric ({v2Gradcam.positive_bbox_cases_evaluated} Pos Scans)</th>
                          <th>V1 Zero-Shot</th>
                          <th>V2 Unified</th>
                          <th>Gain</th>
                        </tr>
                      </thead>
                      <tbody>
                        <tr>
                          <td>Pointing Game (Strict)</td>
                          <td className="mono">{fmtNum(v2Gradcam.v1_pediatric_zeroshot?.pointing_game_accuracy_strict_pct, 2)}%</td>
                          <td className="mono" style={{ fontWeight: 700 }}>{fmtNum(v2Gradcam.v2_unified_dual_cohort?.pointing_game_accuracy_strict_pct, 2)}%</td>
                          <td className="mono" style={{ color: 'var(--ok)', fontWeight: 700 }}>+{fmtNum(v2Gradcam.localization_deltas?.pointing_game_strict_gain_pct, 2)}%</td>
                        </tr>
                        <tr>
                          <td>Pointing Game (15px Tol.)</td>
                          <td className="mono">{fmtNum(v2Gradcam.v1_pediatric_zeroshot?.pointing_game_accuracy_15px_pct, 2)}%</td>
                          <td className="mono" style={{ fontWeight: 700 }}>{fmtNum(v2Gradcam.v2_unified_dual_cohort?.pointing_game_accuracy_15px_pct, 2)}%</td>
                          <td className="mono" style={{ color: 'var(--ok)', fontWeight: 700 }}>+{fmtNum(v2Gradcam.localization_deltas?.pointing_game_15px_gain_pct, 2)}%</td>
                        </tr>
                        <tr>
                          <td>Mean Heatmap IoU (50% Peak)</td>
                          <td className="mono">{fmtNum(v2Gradcam.v1_pediatric_zeroshot?.mean_iou_at_0_50, 4)}</td>
                          <td className="mono" style={{ fontWeight: 700 }}>{fmtNum(v2Gradcam.v2_unified_dual_cohort?.mean_iou_at_0_50, 4)}</td>
                          <td className="mono" style={{ color: 'var(--ok)', fontWeight: 700 }}>+{fmtNum(v2Gradcam.localization_deltas?.mean_iou_0_50_gain, 4)}</td>
                        </tr>
                      </tbody>
                    </table>
                  </div>
                </div>
              </div>
            )}

            {v2Thresholds && (
              <div className="panel">
                <div className="panel-header">
                  <div className="panel-title">Cohort-Calibrated Operating Thresholds</div>
                  <span className="chip mono">{v2Thresholds.val_samples_count} val scans</span>
                </div>
                <div className="panel-body" style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                  {[
                    { name: 'Adult Cohort (>=18y)', info: v2Thresholds.cohorts?.adult },
                    { name: 'Pediatric Cohort (<18y)', info: v2Thresholds.cohorts?.pediatric },
                    { name: 'Unified Overall Default', info: v2Thresholds },
                  ]
                    .filter((x) => Boolean(x.info))
                    .map(({ name, info }) => (
                      <div
                        key={name}
                        style={{
                          display: 'flex',
                          justifyContent: 'space-between',
                          alignItems: 'center',
                          padding: '10px 12px',
                          borderRadius: 9,
                          backgroundColor: 'var(--bg-subtle)',
                          border: '1px solid var(--border-subtle)',
                        }}
                      >
                        <div>
                          <div style={{ fontSize: '0.82rem', fontWeight: 700 }}>{name}</div>
                          <div className="mono" style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
                            Val AUC {fmtNum(info.val_roc_auc, 4)} · {info.band_empty ? 'Single cutoff' : 'Dual gray-zone band'}
                          </div>
                        </div>
                        <span className="chip accent mono">
                          {info.band_empty ? `Cutoff ${fmtNum(info.t_high, 4)}` : `${fmtNum(info.t_low, 4)}–${fmtNum(info.t_high, 4)}`}
                        </span>
                      </div>
                    ))}
                </div>
              </div>
            )}
          </div>
        </div>
      )}

      {/* TAB 3: EXTERNAL NIH CHESTX-RAY14 STRESS TEST */}
      {subTab === 'nih' && v3Nih && (
        <div className="panel">
          <div className="panel-header" style={{ flexWrap: 'wrap' }}>
            <div>
              <div className="panel-title">External Zero-Shot NIH ChestX-ray14 Confounder Stress Test</div>
              <div style={{ fontSize: '0.76rem', color: 'var(--text-secondary)', marginTop: 3 }}>
                Evaluated on n={v3Nih.cohort_counts?.adult_kept_ge_18y} adult scans using T_adult={fmtNum(v3Nih.temperature_adult, 4)}.
                Shows Rule-Out Normal (Green), Gray-Zone Review (Amber), and Positive Triage (Red).
              </div>
            </div>
            <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
              <span className="chip ok mono">No Finding Spec: {fmtPct(v3Nih.clean_normal_specificity_no_finding?.specificity_below_t_high, 2)}</span>
              <span className="chip accent mono">Pneumonia vs Clean AUC: {fmtNum(v3Nih.external_roc_auc?.pneumonia_vs_clean_no_finding, 4)}</span>
            </div>
          </div>

          <div className="panel-body">
            <div className="data-table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>NIH Finding (Excl. Co-Labeled Pneumonia)</th>
                    <th>n</th>
                    <th style={{ minWidth: 230 }}>Triage Distribution (Norm / Uncertain / Pos)</th>
                    <th>Pos / FP %</th>
                    <th>Mean Prob</th>
                  </tr>
                </thead>
                <tbody>
                  {[
                    v3Nih.pneumonia_detection_nih_adult?.calibrated_operating_point,
                    ...(v3Nih.confounder_pathology_breakdown_excluding_pneumonia?.pathologies || []),
                    v3Nih.clean_normal_specificity_no_finding?.calibrated_operating_point_breakdown,
                  ]
                    .filter(Boolean)
                    .map((row: any) => (
                      <tr key={row.label}>
                        <td style={{ fontWeight: row.label === 'Pneumonia' || row.label === 'No Finding' ? 700 : 500 }}>
                          {row.label}
                        </td>
                        <td className="mono">{row.n}</td>
                        <td>
                          <div className="stacked-bar" title={`Normal ${row.normal_triage_pct}% · Uncertain ${row.uncertain_triage_pct}% · Positive ${row.positive_triage_pct}%`}>
                            <div style={{ width: `${row.normal_triage_pct}%`, backgroundColor: 'var(--ok)' }} />
                            <div style={{ width: `${row.uncertain_triage_pct}%`, backgroundColor: 'var(--warn)' }} />
                            <div style={{ width: `${row.positive_triage_pct}%`, backgroundColor: 'var(--danger)' }} />
                          </div>
                          <div className="mono" style={{ fontSize: '0.68rem', color: 'var(--text-muted)', marginTop: 3 }}>
                            {fmtNum(row.normal_triage_pct, 1)}% / {fmtNum(row.uncertain_triage_pct, 1)}% / {fmtNum(row.positive_triage_pct, 1)}%
                          </div>
                        </td>
                        <td className="mono" style={{ fontWeight: 700 }}>{fmtNum(row.positive_triage_pct, 2)}%</td>
                        <td className="mono">{fmtNum(row.mean_calibrated_prob, 4)}</td>
                      </tr>
                    ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {/* TAB 4: ONNX RUNTIME, ARCHITECTURES, ABLATIONS & V1 COHORT */}
      {subTab === 'runtime' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
          {Array.isArray(v3Onnx?.variants) && (
            <div className="panel">
              <div className="panel-header">
                <div className="panel-title">ONNX FP32 vs. Dynamic INT8 CPU Inference Benchmark</div>
                <span className="chip accent mono">OMP_NUM_THREADS={v3Onnx.benchmark_config?.omp_num_threads}</span>
              </div>
              <div className="panel-body">
                <div className="data-table-wrap">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Model</th>
                        <th>Runtime</th>
                        <th>Disk Size</th>
                        <th>Single P50 / P95</th>
                        <th>Speedup</th>
                        <th>5-TTA P50</th>
                        <th>Combined AUC</th>
                        <th>Max Drift</th>
                      </tr>
                    </thead>
                    <tbody>
                      {v3Onnx.variants.map((r: any, idx: number) => (
                        <tr key={`${r.model_key}-${r.runtime}-${idx}`}>
                          <td className="mono" style={{ fontWeight: 600 }}>{r.model_key}</td>
                          <td>{r.runtime}</td>
                          <td className="mono">{fmtNum(r.disk_size_mb, 2)} MB</td>
                          <td className="mono">{fmtNum(r.single_scan_p50_ms, 2)} / {fmtNum(r.single_scan_p95_ms, 2)} ms</td>
                          <td className="mono" style={{ fontWeight: 700 }}>{fmtNum(r.speedup_vs_pytorch_fp32, 2)}x</td>
                          <td className="mono">{fmtNum(r.tta_5pass_p50_ms, 2)} ms</td>
                          <td className="mono" style={{ fontWeight: 700 }}>{fmtNum(r.test_auc_combined, 4)}</td>
                          <td className="mono">{fmtNum(r.max_abs_prob_drift, 6)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          )}

          <div className="split-2">
            <div className="panel">
              <div className="panel-header">
                <div className="panel-title">Pediatric Confusion Matrix &amp; Subtypes</div>
                <span className="chip mono">Cut {fmtNum(tm.operating_threshold, 4)}</span>
              </div>
              <div className="panel-body" style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                <div className="zone-grid">
                  <div className="zone-cell"><div style={{ fontSize: '0.7rem', color: 'var(--ok)', fontWeight: 700 }}>TN</div><div className="mono" style={{ fontSize: '1.3rem', fontWeight: 700 }}>{cm.true_negatives}</div></div>
                  <div className="zone-cell"><div style={{ fontSize: '0.7rem', color: 'var(--danger)', fontWeight: 700 }}>FP</div><div className="mono" style={{ fontSize: '1.3rem', fontWeight: 700 }}>{cm.false_positives}</div></div>
                  <div className="zone-cell"><div style={{ fontSize: '0.7rem', color: 'var(--warn)', fontWeight: 700 }}>FN</div><div className="mono" style={{ fontSize: '1.3rem', fontWeight: 700 }}>{cm.false_negatives}</div></div>
                  <div className="zone-cell"><div style={{ fontSize: '0.7rem', color: 'var(--accent)', fontWeight: 700 }}>TP</div><div className="mono" style={{ fontSize: '1.3rem', fontWeight: 700 }}>{cm.true_positives}</div></div>
                </div>
                {subtype && (
                  <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                    {subtype.BACTERIA && <span className="chip ok mono">Bacteria {subtype.BACTERIA.recall_pct}% ({subtype.BACTERIA.correct}/{subtype.BACTERIA.total})</span>}
                    {subtype.VIRUS && <span className="chip accent mono">Virus {subtype.VIRUS.recall_pct}% ({subtype.VIRUS.correct}/{subtype.VIRUS.total})</span>}
                    {subtype.NORMAL && <span className="chip mono">Normal {subtype.NORMAL.specificity_pct}% ({subtype.NORMAL.correct}/{subtype.NORMAL.total})</span>}
                  </div>
                )}
              </div>
            </div>

            {shortcutAudit.length > 0 && (
              <div className="panel">
                <div className="panel-header">
                  <div className="panel-title">Spatial Shortcut Audit (Test Split)</div>
                </div>
                <div className="panel-body">
                  <div className="data-table-wrap">
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>Model</th>
                          <th>Region</th>
                          <th>AUC</th>
                          <th>Recall</th>
                          <th>Spec</th>
                        </tr>
                      </thead>
                      <tbody>
                        {shortcutAudit.map((e: any) => (
                          <tr key={e.model_name}>
                            <td className="mono" style={{ fontWeight: 600 }}>{e.model_name}</td>
                            <td>{e.input_region}</td>
                            <td className="mono">{fmtNum(e.test_roc_auc, 4)}</td>
                            <td className="mono">{fmtPct(e.sensitivity_recall, 2)}</td>
                            <td className="mono">{fmtPct(e.specificity, 2)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              </div>
            )}
          </div>

          {comparison.length > 0 && (
            <div className="panel">
              <div className="panel-header">
                <div className="panel-title">Architecture Matrix &amp; Loss/CLAHE Ablations</div>
              </div>
              <div className="panel-body" style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
                <div className="data-table-wrap">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Architecture</th>
                        <th>Params</th>
                        <th>CPU ms</th>
                        <th>Cutoff</th>
                        <th>Test AUC</th>
                        <th>Recall</th>
                        <th>Spec</th>
                      </tr>
                    </thead>
                    <tbody>
                      {comparison.map((row: any) => (
                        <tr key={row.Model}>
                          <td style={{ fontWeight: 600 }}>{row.Model}</td>
                          <td className="mono">{typeof row.Parameters === 'number' ? `${(row.Parameters / 1e6).toFixed(2)}M` : 'N/A'}</td>
                          <td className="mono">{fmtNum(row.CPU_Latency_ms, 1)}</td>
                          <td className="mono">{fmtNum(row.Operating_Cutoff, 4)}</td>
                          <td className="mono" style={{ fontWeight: 700 }}>{fmtNum(row.Test_AUC, 4)}</td>
                          <td className="mono">{fmtPct(row.Test_Recall, 2)}</td>
                          <td className="mono">{fmtPct(row.Test_Specificity, 2)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>

                {ablations.length > 0 && (
                  <div className="data-table-wrap">
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>EfficientNet-B0 Ablation</th>
                          <th>Loss</th>
                          <th>CLAHE</th>
                          <th>Cutoff</th>
                          <th>Test AUC</th>
                          <th>Recall</th>
                          <th>Spec</th>
                        </tr>
                      </thead>
                      <tbody>
                        {ablations.map((r: any) => (
                          <tr key={r.Variant}>
                            <td style={{ fontWeight: 600 }}>{r.Variant}</td>
                            <td>{r.Loss_Function}</td>
                            <td className="mono">{r.CLAHE}</td>
                            <td className="mono">{fmtNum(r.Operating_Cutoff, 4)}</td>
                            <td className="mono" style={{ fontWeight: 700 }}>{fmtNum(r.Test_AUC, 4)}</td>
                            <td className="mono">{fmtPct(r.Test_Recall, 2)}</td>
                            <td className="mono">{fmtPct(r.Test_Specificity, 2)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
