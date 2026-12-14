import React, { useEffect, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  ClipboardCheck,
  FileText,
  Printer,
  ShieldAlert,
} from 'lucide-react';
import { FeedbackSummary, PredictionResponse } from '../types/api';
import { printClinicalSummary } from './PrintReport';

const ZONE_ORDER = [
  'Right Upper',
  'Left Upper',
  'Right Mid',
  'Left Mid',
  'Right Lower',
  'Left Lower',
];

interface DiagnosticInspectorProps {
  prediction: PredictionResponse | null;
  filename?: string;
  titlePrefix?: string;
  feedbackSummary?: FeedbackSummary | null;
  onFeedbackRecorded?: (summary: FeedbackSummary) => void;
}

export const DiagnosticInspector: React.FC<DiagnosticInspectorProps> = ({
  prediction,
  filename = 'uploaded_scan',
  titlePrefix,
  feedbackSummary,
  onFeedbackRecorded,
}) => {
  const [inspectorTab, setInspectorTab] = useState<'findings' | 'review'>('findings');
  const [notes, setNotes] = useState<string>('');
  const [submitting, setSubmitting] = useState<boolean>(false);
  const [feedbackStatus, setFeedbackStatus] = useState<{ ok: boolean; msg: string } | null>(null);

  useEffect(() => {
    setFeedbackStatus(null);
    setNotes('');
  }, [prediction?.scan_id, filename]);

  if (!prediction) {
    return (
      <aside className="panel pacs-inspector-col">
        <div className="panel-header">
          <div className="panel-title">
            <FileText size={14} strokeWidth={1.75} />
            <span>Quantitative Assessment</span>
          </div>
          <span className="chip">Awaiting Study</span>
        </div>
        <div className="panel-body">
          <p style={{ fontSize: '0.82rem', color: 'var(--text-secondary)', lineHeight: 1.55, margin: '0 0 14px' }}>
            Calibrated probability, TTA uncertainty bounds, 6-zone Grad-CAM++ distribution, and clinician sign-off
            controls appear once a radiograph is processed.
          </p>
          <div
            style={{
              padding: '10px 12px',
              borderRadius: 8,
              backgroundColor: 'var(--bg-subtle)',
              border: '1px solid var(--border-subtle)',
              fontSize: '0.75rem',
              color: 'var(--text-muted)',
            }}
          >
            Model output, requires radiologist review.
          </div>
        </div>
      </aside>
    );
  }

  const calProb = prediction.calibrated_probability ?? prediction.probability_mean;
  const rawProb = prediction.raw_probability ?? prediction.probability_mean;
  const cutoffLow = prediction.calibrated_t_low ?? prediction.t_low;
  const cutoffHigh = prediction.calibrated_t_high ?? prediction.t_high;

  const semanticClass =
    prediction.tier === 'ELEVATED_SCORE' ? 'danger' : prediction.tier === 'BORDERLINE' ? 'warn' : 'ok';
  const fillCss =
    prediction.tier === 'ELEVATED_SCORE'
      ? 'var(--danger)'
      : prediction.tier === 'BORDERLINE'
      ? 'var(--warn)'
      : 'var(--ok)';
  const tierLabel =
    prediction.tier === 'ELEVATED_SCORE'
      ? 'Elevated Score'
      : prediction.tier === 'BORDERLINE'
      ? 'Borderline Band'
      : 'Low Score';

  const confClass = prediction.confidence_tier.startsWith('High')
    ? 'ok'
    : prediction.confidence_tier.startsWith('Uncertain')
    ? 'warn'
    : 'accent';

  const submitVerdict = async (
    verdict: 'confirmed_ai' | 'false_positive' | 'false_negative',
    correctedLabel: string,
  ) => {
    setSubmitting(true);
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
          probability: calProb,
          confidence_tier: prediction.confidence_tier,
          dominant_zone: prediction.dominant_zone,
          clinician_verdict: verdict,
          corrected_label: correctedLabel,
          radiologist_notes: notes,
        }),
      });
      const json = await res.json();
      if (!res.ok) throw new Error(json.detail || `Error ${res.status}`);
      setFeedbackStatus({ ok: true, msg: `Recorded '${verdict}' to clinical audit log.` });
      if (json.summary && onFeedbackRecorded) {
        onFeedbackRecorded(json.summary);
      }
    } catch (err: any) {
      setFeedbackStatus({ ok: false, msg: err?.message || 'Unable to log audit feedback' });
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <aside className="panel pacs-inspector-col">
      {/* Header */}
      <div className="panel-header">
        <div className="panel-title">
          <FileText size={14} strokeWidth={1.75} />
          <span>{titlePrefix || 'Diagnostic Assessment'}</span>
        </div>
        <button
          type="button"
          className="btn"
          style={{ padding: '4px 9px', fontSize: '0.73rem' }}
          onClick={() => printClinicalSummary(prediction, filename)}
        >
          <Printer size={13} strokeWidth={1.75} />
          <span>Report</span>
        </button>
      </div>

      <div className="panel-body" style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
        {/* Score Summary Box */}
        <div
          style={{
            padding: 12,
            borderRadius: 10,
            backgroundColor: 'var(--bg-elevated)',
            border: '1px solid var(--border-subtle)',
          }}
        >
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', gap: 10 }}>
            <div>
              <span className={`chip ${semanticClass}`} style={{ marginBottom: 6 }}>
                {prediction.tier === 'LOW_SCORE' ? (
                  <CheckCircle2 size={13} strokeWidth={2} />
                ) : (
                  <AlertTriangle size={13} strokeWidth={2} />
                )}
                <span>{tierLabel}</span>
              </span>
              <div style={{ fontSize: '0.74rem', color: 'var(--text-secondary)' }}>
                {prediction.display_name || prediction.model_id}
              </div>
              <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)', marginTop: 2 }}>
                Cohort: <strong style={{ color: 'var(--text-primary)' }}>{prediction.cohort_used}</strong> ·{' '}
                {prediction.runtime_used || 'pytorch'}
                {prediction.inference_latency_ms !== undefined ? ` (${prediction.inference_latency_ms} ms)` : ''}
              </div>
            </div>

            <div style={{ textAlign: 'right' }}>
              <div className="mono" style={{ fontSize: '1.65rem', fontWeight: 700, lineHeight: 1.05, color: fillCss }}>
                {(calProb * 100).toFixed(1)}%
              </div>
              <div className="mono" style={{ fontSize: '0.72rem', color: 'var(--text-muted)', marginTop: 2 }}>
                {prediction.tta_enabled ? `± ${(prediction.uncertainty_std * 100).toFixed(2)}% TTA` : 'Single Pass'}
              </div>
            </div>
          </div>

          {/* Probability Track */}
          <div style={{ marginTop: 12 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.7rem', color: 'var(--text-muted)', marginBottom: 5 }}>
              <span>0% Normal</span>
              <span className="mono" style={{ color: 'var(--text-primary)', fontWeight: 600 }}>
                {prediction.is_single_cutoff
                  ? `Cutoff ${(cutoffHigh * 100).toFixed(1)}%`
                  : `Band ${(cutoffLow * 100).toFixed(1)}%–${(cutoffHigh * 100).toFixed(1)}%`}
              </span>
              <span>100% Positive</span>
            </div>
            <div className="meter-track">
              <div
                className="meter-fill"
                style={{
                  width: `${Math.min(100, Math.max(0, calProb * 100))}%`,
                  backgroundColor: fillCss,
                }}
              />
              {!prediction.is_single_cutoff && (
                <div
                  className="threshold-tick"
                  title={`Calibrated T_low: ${cutoffLow.toFixed(4)}`}
                  style={{ left: `${cutoffLow * 100}%`, backgroundColor: '#64748b' }}
                />
              )}
              <div
                className="threshold-tick"
                title={`Calibrated T_high: ${cutoffHigh.toFixed(4)}`}
                style={{ left: `${cutoffHigh * 100}%`, backgroundColor: 'var(--text-primary)' }}
              />
            </div>
          </div>

          {/* Calibrated vs Raw strip */}
          <div
            className="mono"
            style={{
              marginTop: 10,
              paddingTop: 8,
              borderTop: '1px solid var(--border-subtle)',
              display: 'flex',
              justifyContent: 'space-between',
              fontSize: '0.7rem',
              color: 'var(--text-secondary)',
            }}
          >
            <span>Raw (T=1): {(rawProb * 100).toFixed(1)}%</span>
            <span>Temp T={(prediction.temperature_applied ?? 1.0).toFixed(3)}</span>
          </div>
        </div>

        {/* Inspector Inner Tabs */}
        <div className="segmented full" role="tablist" aria-label="Inspector details">
          <button
            type="button"
            className={`seg-btn ${inspectorTab === 'findings' ? 'active' : ''}`}
            onClick={() => setInspectorTab('findings')}
          >
            <span>Findings &amp; Zones</span>
          </button>
          <button
            type="button"
            className={`seg-btn ${inspectorTab === 'review' ? 'active' : ''}`}
            onClick={() => setInspectorTab('review')}
          >
            <ClipboardCheck size={13} strokeWidth={1.75} />
            <span>Sign-Off &amp; Export</span>
          </button>
        </div>

        {inspectorTab === 'findings' ? (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
            {/* Uncertainty Tier & 95% Interval */}
            <div
              style={{
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'space-between',
                gap: 8,
                flexWrap: 'wrap',
              }}
            >
              <span className={`chip ${confClass}`}>{prediction.confidence_tier}</span>
              <span className="mono" style={{ fontSize: '0.72rem', color: 'var(--text-secondary)' }}>
                CI [{(prediction.ci_95_approx[0] * 100).toFixed(1)}%, {(prediction.ci_95_approx[1] * 100).toFixed(1)}%]
              </span>
            </div>

            {/* 6-Zone Anatomical Saliency */}
            <div>
              <div
                style={{
                  display: 'flex',
                  justifyContent: 'space-between',
                  alignItems: 'center',
                  marginBottom: 8,
                }}
              >
                <span style={{ fontSize: '0.76rem', fontWeight: 700, color: 'var(--text-secondary)' }}>
                  6-Zone Lung Saliency (R / L)
                </span>
                <span className="chip accent" style={{ fontSize: '0.7rem', padding: '2px 7px' }}>
                  Peak: {prediction.dominant_zone}
                </span>
              </div>
              <div className="zone-grid">
                {ZONE_ORDER.map((zone) => {
                  const pct = (prediction.zone_activations?.[zone] ?? 0) * 100;
                  const isPeak = zone === prediction.dominant_zone;
                  return (
                    <div key={zone} className={`zone-cell ${isPeak ? 'dominant' : ''}`}>
                      <div
                        style={{
                          display: 'flex',
                          justifyContent: 'space-between',
                          fontSize: '0.72rem',
                          marginBottom: 5,
                        }}
                      >
                        <span style={{ fontWeight: isPeak ? 700 : 500, color: isPeak ? 'var(--text-primary)' : 'var(--text-secondary)' }}>
                          {zone}
                        </span>
                        <span className="mono" style={{ fontWeight: 700 }}>
                          {pct.toFixed(1)}%
                        </span>
                      </div>
                      <div className="meter-track" style={{ height: 5 }}>
                        <div
                          className="meter-fill"
                          style={{
                            width: `${Math.min(100, pct)}%`,
                            backgroundColor: isPeak ? 'var(--accent)' : '#64748b',
                          }}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>

            {/* Screening Note */}
            <div
              style={{
                padding: 11,
                borderRadius: 9,
                backgroundColor: 'var(--bg-subtle)',
                border: '1px solid var(--border-subtle)',
                fontSize: '0.78rem',
                lineHeight: 1.5,
                color: 'var(--text-secondary)',
              }}
            >
              {prediction.screening_note || prediction.recommendation}
            </div>
          </div>
        ) : (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <span style={{ fontSize: '0.78rem', fontWeight: 700 }}>Radiologist Sign-Off</span>
              {feedbackSummary && (
                <span className="chip mono" style={{ fontSize: '0.7rem' }}>
                  {feedbackSummary.total_reviewed} audited
                  {feedbackSummary.agreement_rate_pct !== null ? ` · ${feedbackSummary.agreement_rate_pct}% agree` : ''}
                </span>
              )}
            </div>

            <div className="field-group">
              <label className="field-label" htmlFor="rad-notes-input">
                Clinical Over-Read Note
              </label>
              <input
                id="rad-notes-input"
                type="text"
                className="text-input"
                placeholder="Optional note (e.g., effusion mimic, RLL infiltrate)"
                value={notes}
                onChange={(e) => setNotes(e.target.value)}
              />
            </div>

            <div style={{ display: 'grid', gridTemplateColumns: '1fr', gap: 7 }}>
              <button
                type="button"
                className="btn btn-ok"
                disabled={submitting}
                onClick={() => submitVerdict('confirmed_ai', prediction.predicted_label)}
              >
                Confirm AI Assessment
              </button>
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 7 }}>
                <button
                  type="button"
                  className="btn btn-warn"
                  disabled={submitting}
                  onClick={() => submitVerdict('false_positive', 'NORMAL')}
                >
                  Flag False Pos
                </button>
                <button
                  type="button"
                  className="btn btn-danger"
                  disabled={submitting}
                  onClick={() => submitVerdict('false_negative', 'PNEUMONIA')}
                >
                  Flag False Neg
                </button>
              </div>
            </div>

            {feedbackStatus && (
              <div className={`alert-banner ${feedbackStatus.ok ? 'ok' : 'error'}`}>
                <ShieldAlert size={14} strokeWidth={2} style={{ flexShrink: 0, marginTop: 1 }} />
                <span>{feedbackStatus.msg}</span>
              </div>
            )}

            <button
              type="button"
              className="btn btn-primary"
              onClick={() => printClinicalSummary(prediction, filename)}
            >
              <Printer size={14} strokeWidth={1.75} />
              <span>Print / Export Clinical Summary</span>
            </button>

            <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)', textAlign: 'center' }}>
              Model output, requires radiologist review.
            </div>
          </div>
        )}
      </div>
    </aside>
  );
};
