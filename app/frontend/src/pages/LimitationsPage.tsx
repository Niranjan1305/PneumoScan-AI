import React, { useEffect, useState } from 'react';
import {
  CheckCircle2,
  Database,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  Sliders,
} from 'lucide-react';
import { FeedbackSummary } from '../types/api';

const fmtNum = (val: number | null | undefined, digits = 4): string =>
  typeof val === 'number' && !Number.isNaN(val) ? val.toFixed(digits) : 'N/A';

const fmtPct = (val: number | null | undefined, digits = 1): string =>
  typeof val === 'number' && !Number.isNaN(val) ? `${(val * 100).toFixed(digits)}%` : 'N/A';

export const LimitationsPage: React.FC = () => {
  const [metrics, setMetrics] = useState<any>(null);
  const [audit, setAudit] = useState<FeedbackSummary | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [refreshing, setRefreshing] = useState<boolean>(false);

  const loadData = async (isRefresh = false) => {
    if (isRefresh) setRefreshing(true);
    try {
      const [mRes, fRes] = await Promise.all([fetch('/metrics'), fetch('/feedback/summary')]);
      if (mRes.ok) {
        setMetrics(await mRes.json());
      }
      if (fRes.ok) {
        setAudit(await fRes.json());
      }
    } finally {
      setLoading(false);
      setRefreshing(false);
    }
  };

  useEffect(() => {
    loadData(false);
  }, []);

  if (loading) {
    return (
      <div className="panel" style={{ padding: 48, textAlign: 'center' }}>
        <div className="skeleton-pulse" style={{ fontSize: '0.9rem', color: 'var(--text-secondary)' }}>
          Loading governance profile &amp; clinical audit telemetry...
        </div>
      </div>
    );
  }

  const v2Comps = Array.isArray(metrics?.v2_domain_shift?.comparisons) ? metrics.v2_domain_shift.comparisons : [];
  const adultSlice = v2Comps.find((x: any) => String(x.test_cohort).includes('Adult Test') && String(x.model).includes('Unified'));
  const pedSlice = v2Comps.find((x: any) => String(x.test_cohort).includes('Pediatric Test') && String(x.model).includes('Unified'));

  const v3Cal = metrics?.v3_calibration_fairness;
  const v3Nih = metrics?.v3_nih_confounders;
  const v3Onnx = metrics?.v3_onnx_benchmark;
  const statsBase = metrics?.shortcut_stats_baseline;

  const age60Plus = v3Cal?.subgroup_fairness_adult_test?.age_bracket_parity?.['60+'];
  const consolidation = v3Nih?.confounder_pathology_breakdown_excluding_pneumonia?.pathologies?.find(
    (p: any) => p.label === 'Consolidation',
  );
  const edema = v3Nih?.confounder_pathology_breakdown_excluding_pneumonia?.pathologies?.find(
    (p: any) => p.label === 'Edema',
  );
  const int8Dense = v3Onnx?.by_model?.densenet_unified?.onnx_int8;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
      {/* Live Clinician-in-the-Loop Audit Telemetry */}
      <div className="panel">
        <div className="panel-header">
          <div className="panel-title">
            <Database size={15} strokeWidth={1.75} />
            <span>Clinician Audit Telemetry (SQLite Audit Log)</span>
          </div>
          <button
            type="button"
            className="btn"
            style={{ padding: '5px 10px', fontSize: '0.74rem' }}
            onClick={() => loadData(true)}
            disabled={refreshing}
          >
            <RefreshCw size={13} strokeWidth={1.75} />
            <span>{refreshing ? 'Refreshing...' : 'Refresh'}</span>
          </button>
        </div>

        <div className="panel-body" style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
          <div className="kpi-strip">
            <div style={{ padding: 12, borderRadius: 9, backgroundColor: 'var(--bg-elevated)', border: '1px solid var(--border-subtle)' }}>
              <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)', fontWeight: 700, textTransform: 'uppercase' }}>Total Reviewed</div>
              <div className="mono" style={{ fontSize: '1.45rem', fontWeight: 700, marginTop: 4 }}>{audit?.total_reviewed ?? 0}</div>
            </div>
            <div style={{ padding: 12, borderRadius: 9, backgroundColor: 'var(--bg-elevated)', border: '1px solid var(--border-subtle)' }}>
              <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)', fontWeight: 700, textTransform: 'uppercase' }}>AI Agreement Rate</div>
              <div className="mono" style={{ fontSize: '1.45rem', fontWeight: 700, marginTop: 4, color: 'var(--ok)' }}>
                {audit?.agreement_rate_pct !== null && audit?.agreement_rate_pct !== undefined ? `${audit.agreement_rate_pct}%` : 'N/A'}
              </div>
            </div>
            <div style={{ padding: 12, borderRadius: 9, backgroundColor: 'var(--bg-elevated)', border: '1px solid var(--border-subtle)' }}>
              <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)', fontWeight: 700, textTransform: 'uppercase' }}>Confirmed / FP</div>
              <div className="mono" style={{ fontSize: '1.45rem', fontWeight: 700, marginTop: 4 }}>
                {audit?.confirmed_ai_count ?? 0} / <span style={{ color: 'var(--warn)' }}>{audit?.false_positive_count ?? 0}</span>
              </div>
            </div>
            <div style={{ padding: 12, borderRadius: 9, backgroundColor: 'var(--bg-elevated)', border: '1px solid var(--border-subtle)' }}>
              <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)', fontWeight: 700, textTransform: 'uppercase' }}>Flagged False Neg</div>
              <div className="mono" style={{ fontSize: '1.45rem', fontWeight: 700, marginTop: 4, color: 'var(--danger)' }}>
                {audit?.false_negative_count ?? 0}
              </div>
            </div>
          </div>

          {audit?.recent_entries && audit.recent_entries.length > 0 ? (
            <div className="data-table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Timestamp</th>
                    <th>Scan</th>
                    <th>Backbone</th>
                    <th>Cohort</th>
                    <th>Prob</th>
                    <th>Clinician Verdict</th>
                    <th>Corrected Label</th>
                    <th>Notes</th>
                  </tr>
                </thead>
                <tbody>
                  {audit.recent_entries.map((row) => (
                    <tr key={row.id}>
                      <td className="mono" style={{ fontSize: '0.72rem' }}>{row.created_at.slice(0, 19).replace('T', ' ')}</td>
                      <td style={{ fontWeight: 600 }}>{row.filename}</td>
                      <td className="mono">{row.model_id}</td>
                      <td className="mono">{row.cohort}</td>
                      <td className="mono">{fmtPct(row.probability, 1)}</td>
                      <td>
                        <span className={`chip ${row.clinician_verdict === 'confirmed_ai' ? 'ok' : row.clinician_verdict === 'false_positive' ? 'warn' : 'danger'}`}>
                          {row.clinician_verdict}
                        </span>
                      </td>
                      <td className="mono">{row.corrected_label}</td>
                      <td style={{ color: 'var(--text-secondary)' }}>{row.radiologist_notes || '—'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <div style={{ padding: '18px 12px', textAlign: 'center', fontSize: '0.8rem', color: 'var(--text-muted)', borderRadius: 8, border: '1px dashed var(--border-subtle)' }}>
              No clinician sign-off records logged yet. Sign off any study inside Diagnostic Console to populate live telemetry.
            </div>
          )}
        </div>
      </div>

      {/* 4 Concise Operational Guardrail & Governance Cards */}
      <div className="split-2">
        <div className="panel">
          <div className="panel-header">
            <div className="panel-title">
              <ShieldCheck size={14} strokeWidth={1.75} color="var(--accent)" />
              <span>1. Dual-Cohort Scope &amp; Age Boundaries</span>
            </div>
          </div>
          <div className="panel-body" style={{ fontSize: '0.82rem', color: 'var(--text-secondary)', lineHeight: 1.6 }}>
            Trained on Kermany pediatric radiographs (test AUC <strong className="mono">{fmtNum(pedSlice?.roc_auc, 4)}</strong>, n=
            <span className="mono">{pedSlice?.samples_count ?? 'N/A'}</span>) and RSNA adult radiographs (test AUC{' '}
            <strong className="mono">{fmtNum(adultSlice?.roc_auc, 4)}</strong>, n=<span className="mono">{adultSlice?.samples_count ?? 'N/A'}</span>).
            Audit telemetry indicates lower recall in adults aged 60+ (<strong className="mono">{fmtPct(age60Plus?.recall, 2)}</strong>,
            AUC <span className="mono">{fmtNum(age60Plus?.roc_auc, 4)}</span>) and score separation across PA vs. AP views, requiring
            radiologist correlation for elderly and portable studies.
          </div>
        </div>

        <div className="panel">
          <div className="panel-header">
            <div className="panel-title">
              <ShieldAlert size={14} strokeWidth={1.75} color="var(--warn)" />
              <span>2. Confounders &amp; Shortcut Discipline</span>
            </div>
          </div>
          <div className="panel-body" style={{ fontSize: '0.82rem', color: 'var(--text-secondary)', lineHeight: 1.6 }}>
            Standardized 5% border cropping and CLAHE reduce collimator shortcuts, though outer-ring statistical baselines remain
            above chance (<span className="mono">{fmtNum(statsBase?.outer_10pct_border_ring_baseline?.test_roc_auc, 4)}</span> AUC). On
            zero-shot external NIH scans (<span className="mono">{v3Nih?.cohort_counts?.adult_kept_ge_18y ?? 'N/A'}</span> adults), non-pneumonia
            airspace opacities trigger elevated false positives — notably Consolidation (
            <strong className="mono">{fmtNum(consolidation?.positive_triage_pct, 2)}%</strong>) and Edema (
            <strong className="mono">{fmtNum(edema?.positive_triage_pct, 2)}%</strong>).
          </div>
        </div>

        <div className="panel">
          <div className="panel-header">
            <div className="panel-title">
              <Sliders size={14} strokeWidth={1.75} color="var(--ok)" />
              <span>3. Calibrated Cutoffs &amp; Quantization Policy</span>
            </div>
          </div>
          <div className="panel-body" style={{ fontSize: '0.82rem', color: 'var(--text-secondary)', lineHeight: 1.6 }}>
            L-BFGS temperature scaling (<span className="mono">T_adult={fmtNum(v3Cal?.temperatures_fitted_on_val?.adult, 4)}</span>,{' '}
            <span className="mono">T_ped={fmtNum(v3Cal?.temperatures_fitted_on_val?.pediatric, 4)}</span>) reduces 15-bin Combined Test ECE to{' '}
            <strong className="mono">{fmtNum(v3Cal?.calibration_evaluation_test?.combined_test_cohort_temp?.after_calibration?.ece, 4)}</strong>.
            Serving restricts execution to lossless PyTorch FP32 or ONNX FP32; uncalibrated dynamic INT8 is disabled due to
            observed AUC degradation (<strong className="mono">{fmtNum(int8Dense?.test_auc_combined, 4)}</strong>, max drift{' '}
            <span className="mono">{fmtNum(int8Dense?.max_abs_prob_drift, 4)}</span>).
          </div>
        </div>

        <div className="panel">
          <div className="panel-header">
            <div className="panel-title">
              <CheckCircle2 size={14} strokeWidth={1.75} color="var(--danger)" />
              <span>4. Mandatory Clinical Sign-Off Guardrail</span>
            </div>
          </div>
          <div className="panel-body" style={{ fontSize: '0.82rem', color: 'var(--text-secondary)', lineHeight: 1.6 }}>
            <strong>Model output, requires radiologist review.</strong> DICOM ingestion strips all PHI identifiers via a strict
            non-identifying metadata allowlist (<span className="mono">PatientAge, PatientSex, ViewPosition, Modality</span>). Saliency maps and
            risk tiers are prioritization aids only and must never be used autonomously for antimicrobial therapy or discharge decisions.
          </div>
        </div>
      </div>
    </div>
  );
};
