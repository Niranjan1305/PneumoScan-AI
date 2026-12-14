import React, { useCallback, useRef, useState } from 'react';
import {
  Columns2,
  Contrast,
  Eye,
  Flame,
  Layers,
  RotateCcw,
  SlidersHorizontal,
  Sparkles,
  Upload,
} from 'lucide-react';
import { DemoSample, DicomMetadata } from '../types/api';

interface StudyViewportProps {
  originalBase64?: string;
  overlayBase64?: string;
  heatmapBase64?: string;
  dicomMeta?: DicomMetadata | null;
  filename?: string;
  isLoading?: boolean;
  demoSamples?: DemoSample[];
  onQuickLoadDemo?: (demoFilename: string) => void;
  onTriggerFilePicker?: () => void;
}

type ViewMode = 'slider' | 'sideBySide' | 'overlay' | 'heatmap' | 'original';

export const StudyViewport: React.FC<StudyViewportProps> = ({
  originalBase64,
  overlayBase64,
  heatmapBase64,
  dicomMeta,
  filename,
  isLoading = false,
  demoSamples = [],
  onQuickLoadDemo,
  onTriggerFilePicker,
}) => {
  const [viewMode, setViewMode] = useState<ViewMode>('slider');
  const [sliderPos, setSliderPos] = useState<number>(50);
  const [heatAlpha, setHeatAlpha] = useState<number>(65);
  const [invertScan, setInvertScan] = useState<boolean>(false);
  const [highContrast, setHighContrast] = useState<boolean>(false);

  const stageRef = useRef<HTMLDivElement>(null);
  const draggingRef = useRef<boolean>(false);

  const updateSliderFromClientX = useCallback((clientX: number) => {
    if (!stageRef.current) return;
    const rect = stageRef.current.getBoundingClientRect();
    if (rect.width <= 0) return;
    const pct = Math.max(0, Math.min(100, ((clientX - rect.left) / rect.width) * 100));
    setSliderPos(pct);
  }, []);

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    draggingRef.current = true;
    e.currentTarget.setPointerCapture(e.pointerId);
    updateSliderFromClientX(e.clientX);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!draggingRef.current) return;
    updateSliderFromClientX(e.clientX);
  };

  const handlePointerUp = () => {
    draggingRef.current = false;
  };

  const imgFilter = [
    invertScan ? 'invert(1)' : '',
    highContrast ? 'contrast(1.25) brightness(1.04)' : '',
  ]
    .filter(Boolean)
    .join(' ') || 'none';

  const hasImages = Boolean(originalBase64 && overlayBase64);
  const origSrc = originalBase64 ? `data:image/png;base64,${originalBase64}` : '';
  const overSrc = overlayBase64 ? `data:image/png;base64,${overlayBase64}` : '';
  const heatSrc = heatmapBase64 ? `data:image/png;base64,${heatmapBase64}` : overSrc;

  const normalSample = demoSamples.find((s) => s.ground_truth_class === 'NORMAL');
  const pneumoniaSample = demoSamples.find((s) => s.ground_truth_class === 'PNEUMONIA');

  return (
    <div className="viewport-stage">
      {/* PACS Toolbar */}
      <div className="viewport-toolbar">
        <div className="segmented" role="tablist" aria-label="Saliency view modes">
          <button
            type="button"
            className={`seg-btn ${viewMode === 'slider' ? 'active' : ''}`}
            onClick={() => setViewMode('slider')}
            disabled={!hasImages}
          >
            <SlidersHorizontal size={13} strokeWidth={1.75} />
            <span>Split</span>
          </button>
          <button
            type="button"
            className={`seg-btn ${viewMode === 'sideBySide' ? 'active' : ''}`}
            onClick={() => setViewMode('sideBySide')}
            disabled={!hasImages}
          >
            <Columns2 size={13} strokeWidth={1.75} />
            <span>Compare</span>
          </button>
          <button
            type="button"
            className={`seg-btn ${viewMode === 'overlay' ? 'active' : ''}`}
            onClick={() => setViewMode('overlay')}
            disabled={!hasImages}
          >
            <Layers size={13} strokeWidth={1.75} />
            <span>Overlay</span>
          </button>
          <button
            type="button"
            className={`seg-btn ${viewMode === 'heatmap' ? 'active' : ''}`}
            onClick={() => setViewMode('heatmap')}
            disabled={!hasImages}
          >
            <Flame size={13} strokeWidth={1.75} />
            <span>Heatmap</span>
          </button>
          <button
            type="button"
            className={`seg-btn ${viewMode === 'original' ? 'active' : ''}`}
            onClick={() => setViewMode('original')}
            disabled={!hasImages}
          >
            <Eye size={13} strokeWidth={1.75} />
            <span>Raw</span>
          </button>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          {viewMode === 'overlay' && hasImages && (
            <label
              style={{
                display: 'inline-flex',
                alignItems: 'center',
                gap: 6,
                fontSize: '0.72rem',
                color: '#94a3b8',
              }}
            >
              <span>Blend</span>
              <input
                type="range"
                min={10}
                max={100}
                value={heatAlpha}
                onChange={(e) => setHeatAlpha(Number(e.target.value))}
                style={{ width: 76, accentColor: '#0ea5e9' }}
              />
              <span className="mono" style={{ width: 32, textAlign: 'right' }}>
                {heatAlpha}%
              </span>
            </label>
          )}

          <button
            type="button"
            className={`seg-btn ${highContrast ? 'active' : ''}`}
            onClick={() => setHighContrast((v) => !v)}
            disabled={!hasImages}
            title="Toggle Window/Level Contrast Boost"
          >
            <Contrast size={13} strokeWidth={1.75} />
            <span>W/L</span>
          </button>
          <button
            type="button"
            className={`seg-btn ${invertScan ? 'active' : ''}`}
            onClick={() => setInvertScan((v) => !v)}
            disabled={!hasImages}
            title="Invert Grayscale Polarity"
          >
            <span>Invert</span>
          </button>
          {(invertScan || highContrast) && (
            <button
              type="button"
              className="seg-btn"
              onClick={() => {
                setInvertScan(false);
                setHighContrast(false);
              }}
              title="Reset Windowing"
            >
              <RotateCcw size={13} strokeWidth={1.75} />
            </button>
          )}
        </div>
      </div>

      {/* Diagnostic Canvas */}
      <div className="viewport-canvas">
        {isLoading ? (
          <div style={{ textAlign: 'center', maxWidth: 320, color: '#cbd5e1' }}>
            <div
              className="skeleton-pulse"
              style={{
                width: 240,
                height: 240,
                margin: '0 auto 14px',
                borderRadius: 10,
                border: '1px solid rgba(56, 189, 248, 0.25)',
                background: 'rgba(15, 23, 42, 0.75)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
              }}
            >
              <Sparkles size={32} strokeWidth={1.5} color="#38bdf8" />
            </div>
            <div style={{ fontSize: '0.86rem', fontWeight: 600 }}>Running Study Inference &amp; Grad-CAM++</div>
            <div style={{ fontSize: '0.75rem', color: '#64748b', marginTop: 4 }}>
              Applying border crop, CLAHE contrast normalization, and saliency extraction
            </div>
          </div>
        ) : !hasImages ? (
          <div style={{ textAlign: 'center', maxWidth: 420, padding: '24px 12px' }}>
            <div
              style={{
                width: 52,
                height: 52,
                margin: '0 auto 14px',
                borderRadius: 12,
                border: '1px solid rgba(148, 163, 184, 0.22)',
                backgroundColor: 'rgba(15, 23, 42, 0.7)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                color: '#38bdf8',
              }}
            >
              <Upload size={22} strokeWidth={1.75} />
            </div>
            <div style={{ fontSize: '1rem', fontWeight: 700, color: '#f1f5f9' }}>PACS Viewport Ready</div>
            <p style={{ fontSize: '0.82rem', color: '#94a3b8', lineHeight: 1.55, margin: '8px 0 18px' }}>
              Load a chest radiograph (PNG, JPEG, or hospital DICOM) to inspect calibrated pneumonia risk, 5-pass TTA
              uncertainty, and 6-zone anatomical Grad-CAM++ attention.
            </p>
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, justifyContent: 'center' }}>
              {onTriggerFilePicker && (
                <button type="button" className="btn btn-primary" onClick={onTriggerFilePicker}>
                  <Upload size={14} strokeWidth={1.75} />
                  <span>Open Radiograph</span>
                </button>
              )}
              {normalSample && onQuickLoadDemo && (
                <button
                  type="button"
                  className="btn"
                  onClick={() => onQuickLoadDemo(normalSample.demo_filename)}
                  style={{ color: '#e2e8f0', borderColor: 'rgba(148,163,184,0.28)', backgroundColor: '#111827' }}
                >
                  <span>Sample: Normal</span>
                </button>
              )}
              {pneumoniaSample && onQuickLoadDemo && (
                <button
                  type="button"
                  className="btn"
                  onClick={() => onQuickLoadDemo(pneumoniaSample.demo_filename)}
                  style={{ color: '#e2e8f0', borderColor: 'rgba(148,163,184,0.28)', backgroundColor: '#111827' }}
                >
                  <span>Sample: Pneumonia</span>
                </button>
              )}
            </div>
          </div>
        ) : (
          <>
            {viewMode === 'slider' && (
              <div
                ref={stageRef}
                onPointerDown={handlePointerDown}
                onPointerMove={handlePointerMove}
                onPointerUp={handlePointerUp}
                onPointerCancel={handlePointerUp}
                style={{
                  position: 'relative',
                  width: '100%',
                  maxWidth: 500,
                  aspectRatio: '1 / 1',
                  borderRadius: 10,
                  overflow: 'hidden',
                  cursor: 'ew-resize',
                  userSelect: 'none',
                  touchAction: 'none',
                  border: '1px solid rgba(148, 163, 184, 0.2)',
                }}
              >
                {/* Bottom layer: Grad-CAM++ Overlay */}
                <img
                  src={overSrc}
                  alt="Grad-CAM++ saliency overlay"
                  draggable={false}
                  style={{
                    position: 'absolute',
                    inset: 0,
                    width: '100%',
                    height: '100%',
                    objectFit: 'contain',
                    filter: imgFilter,
                  }}
                />
                {/* Top layer: Original clipped via hardware-accelerated clip-path */}
                <img
                  src={origSrc}
                  alt="Original preprocessed radiograph"
                  draggable={false}
                  style={{
                    position: 'absolute',
                    inset: 0,
                    width: '100%',
                    height: '100%',
                    objectFit: 'contain',
                    clipPath: `inset(0 ${100 - sliderPos}% 0 0)`,
                    filter: imgFilter,
                  }}
                />
                {/* Vertical Divider Hairline */}
                <div
                  style={{
                    position: 'absolute',
                    top: 0,
                    bottom: 0,
                    left: `${sliderPos}%`,
                    width: 2,
                    backgroundColor: '#38bdf8',
                    transform: 'translateX(-50%)',
                    pointerEvents: 'none',
                    boxShadow: '0 0 10px rgba(56, 189, 248, 0.6)',
                  }}
                />
                <div
                  style={{
                    position: 'absolute',
                    top: 10,
                    left: 10,
                  }}
                  className="hud-badge mono"
                >
                  ORIGINAL
                </div>
                <div
                  style={{
                    position: 'absolute',
                    top: 10,
                    right: 10,
                  }}
                  className="hud-badge mono"
                >
                  GRAD-CAM++
                </div>
              </div>
            )}

            {viewMode === 'sideBySide' && (
              <div
                style={{
                  display: 'grid',
                  gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))',
                  gap: 12,
                  width: '100%',
                }}
              >
                <div style={{ textAlign: 'center' }}>
                  <div className="mono" style={{ fontSize: '0.7rem', color: '#94a3b8', marginBottom: 6 }}>
                    PREPROCESSED INPUT
                  </div>
                  <img
                    src={origSrc}
                    alt="Original chest radiograph"
                    style={{ width: '100%', maxHeight: 440, objectFit: 'contain', borderRadius: 8, filter: imgFilter }}
                  />
                </div>
                <div style={{ textAlign: 'center' }}>
                  <div className="mono" style={{ fontSize: '0.7rem', color: '#94a3b8', marginBottom: 6 }}>
                    GRAD-CAM++ SALIENCY
                  </div>
                  <img
                    src={overSrc}
                    alt="Grad-CAM++ overlay"
                    style={{ width: '100%', maxHeight: 440, objectFit: 'contain', borderRadius: 8, filter: imgFilter }}
                  />
                </div>
              </div>
            )}

            {viewMode === 'overlay' && (
              <div
                style={{
                  position: 'relative',
                  width: '100%',
                  maxWidth: 500,
                  aspectRatio: '1 / 1',
                }}
              >
                <img
                  src={origSrc}
                  alt="Base radiograph"
                  style={{
                    position: 'absolute',
                    inset: 0,
                    width: '100%',
                    height: '100%',
                    objectFit: 'contain',
                    borderRadius: 8,
                    filter: imgFilter,
                  }}
                />
                <img
                  src={overSrc}
                  alt="Blended Grad-CAM++ overlay"
                  style={{
                    position: 'absolute',
                    inset: 0,
                    width: '100%',
                    height: '100%',
                    objectFit: 'contain',
                    borderRadius: 8,
                    opacity: heatAlpha / 100,
                    filter: imgFilter,
                  }}
                />
              </div>
            )}

            {viewMode === 'heatmap' && (
              <img
                src={heatSrc}
                alt="Grad-CAM++ raw heatmap"
                style={{ maxWidth: '100%', maxHeight: 490, objectFit: 'contain', borderRadius: 8, filter: imgFilter }}
              />
            )}

            {viewMode === 'original' && (
              <img
                src={origSrc}
                alt="Preprocessed grayscale radiograph"
                style={{ maxWidth: '100%', maxHeight: 490, objectFit: 'contain', borderRadius: 8, filter: imgFilter }}
              />
            )}

            {/* Bottom Corner PACS Study HUD */}
            <div
              style={{
                position: 'absolute',
                left: 12,
                right: 12,
                bottom: 12,
                display: 'flex',
                justifyContent: 'space-between',
                alignItems: 'center',
                gap: 8,
                flexWrap: 'wrap',
                pointerEvents: 'none',
              }}
            >
              {filename && <span className="hud-badge mono">{filename}</span>}
              {dicomMeta && (
                <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                  <span className="hud-badge mono">
                    {dicomMeta.modality || 'CXR'} · {dicomMeta.view_position || 'N/A'} · AGE{' '}
                    {dicomMeta.patient_age_raw || 'UNK'} · SEX {dicomMeta.patient_sex || 'N/A'} ·{' '}
                    {dicomMeta.photometric_interpretation}
                  </span>
                  {dicomMeta.phi_stripped && (
                    <span className="hud-badge mono" style={{ color: '#34d399', borderColor: 'rgba(16,185,129,0.4)' }}>
                      PHI STRIPPED
                    </span>
                  )}
                </div>
              )}
            </div>
          </>
        )}
      </div>
    </div>
  );
};
