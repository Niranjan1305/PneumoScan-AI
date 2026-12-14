import React, { useEffect, useRef, useState } from 'react';
import {
  AlertCircle,
  Layers,
  ListOrdered,
  Play,
  ScanLine,
  UploadCloud,
} from 'lucide-react';
import { DiagnosticInspector } from '../components/DiagnosticInspector';
import { StudyViewport } from '../components/StudyViewport';
import {
  BatchItem,
  BatchResponse,
  DemoSample,
  FeedbackSummary,
  PredictionResponse,
  RegisteredModel,
} from '../types/api';

const MAX_BATCH_SCANS = 20;

export const AnalyzePage: React.FC = () => {
  const [mode, setMode] = useState<'single' | 'batch'>('single');
  const [models, setModels] = useState<RegisteredModel[]>([]);
  const [selectedModelId, setSelectedModelId] = useState<string>('densenet_unified');
  const [cohort, setCohort] = useState<'auto' | 'adult' | 'pediatric'>('auto');
  const [runtime, setRuntime] = useState<'pytorch' | 'onnx'>('onnx');
  const [enableTta, setEnableTta] = useState<boolean>(true);
  const [dragging, setDragging] = useState<boolean>(false);

  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [selectedFilename, setSelectedFilename] = useState<string>('');
  const [isLoading, setIsLoading] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [prediction, setPrediction] = useState<PredictionResponse | null>(null);

  const [demoSamples, setDemoSamples] = useState<DemoSample[]>([]);
  const [selectedDemo, setSelectedDemo] = useState<string>('');
  const [feedbackSummary, setFeedbackSummary] = useState<FeedbackSummary | null>(null);

  // Batch worklist state
  const [batchFiles, setBatchFiles] = useState<File[]>([]);
  const [batchLoading, setBatchLoading] = useState<boolean>(false);
  const [batchError, setBatchError] = useState<string | null>(null);
  const [batchResponse, setBatchResponse] = useState<BatchResponse | null>(null);
  const [selectedBatchItem, setSelectedBatchItem] = useState<BatchItem | null>(null);

  const singleInputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    fetch('/models')
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => {
        if (data && Array.isArray(data.models)) {
          setModels(data.models);
          const defId = data.default_model_id || 'densenet_unified';
          setSelectedModelId(defId);
          const defMeta = data.models.find((m: RegisteredModel) => m.model_id === defId);
          setRuntime(defMeta?.onnx_available ? 'onnx' : 'pytorch');
        }
      })
      .catch(() => {});

    fetch('/demo-samples')
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => {
        if (data && Array.isArray(data.samples)) {
          const seen = new Set<string>();
          const unique = (data.samples as DemoSample[]).filter((s) => {
            if (!s.demo_filename || seen.has(s.demo_filename)) return false;
            seen.add(s.demo_filename);
            return true;
          });
          setDemoSamples(unique);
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
  const onnxSupported = selectedModelMeta
    ? Boolean(selectedModelMeta.onnx_available)
    : selectedModelId === 'densenet_unified' || selectedModelId === 'efficientnet_b0';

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
        throw new Error(errJson.detail || `Server returned error ${res.status}`);
      }
      const data: PredictionResponse = await res.json();
      setPrediction(data);
    } catch (err: any) {
      setErrorMsg(err?.message || 'Prediction failed');
    } finally {
      setIsLoading(false);
    }
  };

  const acceptSingleFile = (file: File) => {
    setSelectedFile(file);
    setSelectedFilename(file.name);
    setSelectedDemo('');
    setErrorMsg(null);
    runPrediction(file);
  };

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      acceptSingleFile(e.target.files[0]);
    }
  };

  const handleDrop = (e: React.DragEvent<HTMLLabelElement>) => {
    e.preventDefault();
    setDragging(false);
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      acceptSingleFile(e.dataTransfer.files[0]);
    }
  };

  const handleQuickDemo = async (demoFn: string) => {
    if (!demoFn) return;
    setSelectedDemo(demoFn);
    setErrorMsg(null);
    setIsLoading(true);

    try {
      const resp = await fetch(`/demo-samples/${demoFn}`);
      if (!resp.ok) throw new Error('Unable to load reference study');
      const blob = await resp.blob();
      const file = new File([blob], demoFn, { type: blob.type || 'image/jpeg' });
      setSelectedFile(file);
      setSelectedFilename(demoFn);
      await runPrediction(file);
    } catch (err: any) {
      setErrorMsg(err?.message || 'Failed to load study');
      setIsLoading(false);
    }
  };

  const handleModelChange = (newModelId: string) => {
    setSelectedModelId(newModelId);
    const meta = models.find((m) => m.model_id === newModelId);
    const canOnnx = meta ? Boolean(meta.onnx_available) : false;
    const nextRuntime: 'pytorch' | 'onnx' = !canOnnx && runtime === 'onnx' ? 'pytorch' : runtime;
    if (nextRuntime !== runtime) {
      setRuntime(nextRuntime);
    }
    if (mode === 'single' && selectedFile) {
      runPrediction(selectedFile, newModelId, cohort, enableTta, nextRuntime);
    }
  };

  const handleCohortChange = (nextCohort: 'auto' | 'adult' | 'pediatric') => {
    setCohort(nextCohort);
    if (mode === 'single' && selectedFile) {
      runPrediction(selectedFile, selectedModelId, nextCohort, enableTta, runtime);
    }
  };

  const handleRuntimeChange = (nextRuntime: 'pytorch' | 'onnx') => {
    setRuntime(nextRuntime);
    if (mode === 'single' && selectedFile) {
      runPrediction(selectedFile, selectedModelId, cohort, enableTta, nextRuntime);
    }
  };

  const handleTtaToggle = (nextTta: boolean) => {
    setEnableTta(nextTta);
    if (mode === 'single' && selectedFile) {
      runPrediction(selectedFile, selectedModelId, cohort, nextTta, runtime);
    }
  };

  const handleBatchPick = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (!e.target.files) return;
    const picked = Array.from(e.target.files);
    if (picked.length > MAX_BATCH_SCANS) {
      setBatchError(`Selected ${picked.length} files. Limit is ${MAX_BATCH_SCANS} scans per batch.`);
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
      setBatchError(err?.message || 'Batch triage failed');
    } finally {
      setBatchLoading(false);
    }
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
      {mode === 'single' ? (
        <div className="pacs-grid">
          {/* Left Rail: Acquisition & Inference Controls */}
          <aside className="panel">
            <div className="panel-header">
              <div className="panel-title">
                <ScanLine size={14} strokeWidth={1.75} />
                <span>Study Controls</span>
              </div>
              <div className="segmented" style={{ padding: 2 }}>
                <button
                  type="button"
                  className="seg-btn active"
                  style={{ padding: '4px 9px', fontSize: '0.73rem' }}
                  onClick={() => setMode('single')}
                >
                  Single
                </button>
                <button
                  type="button"
                  className="seg-btn"
                  style={{ padding: '4px 9px', fontSize: '0.73rem' }}
                  onClick={() => setMode('batch')}
                >
                  Batch
                </button>
              </div>
            </div>

            <div className="panel-body" style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
              {/* Dropzone */}
              <label
                className={`dropzone ${dragging ? 'dragging' : ''}`}
                onDragOver={(e) => {
                  e.preventDefault();
                  setDragging(true);
                }}
                onDragLeave={() => setDragging(false)}
                onDrop={handleDrop}
              >
                <input
                  ref={singleInputRef}
                  type="file"
                  accept="image/jpeg,image/png,.dcm,.dicom"
                  hidden
                  onChange={handleFileChange}
                />
                <UploadCloud size={26} strokeWidth={1.75} color="var(--accent)" style={{ marginBottom: 8 }} />
                <div style={{ fontSize: '0.82rem', fontWeight: 600 }}>Drop radiograph or browse</div>
                <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)', marginTop: 2 }}>
                  PNG · JPEG · DICOM (.dcm)
                </div>
                {selectedFilename && (
                  <span className="chip accent mono" style={{ marginTop: 10, maxWidth: '100%', overflow: 'hidden', textOverflow: 'ellipsis' }}>
                    {selectedFilename}
                  </span>
                )}
              </label>

              {/* Quick Reference Study Selector */}
              <div className="field-group">
                <label className="field-label" htmlFor="ref-study-select">
                  <span>Reference Case Library</span>
                  <span className="mono" style={{ color: 'var(--text-muted)' }}>
                    {demoSamples.length}
                  </span>
                </label>
                <select
                  id="ref-study-select"
                  className="select-input"
                  value={selectedDemo}
                  onChange={(e) => handleQuickDemo(e.target.value)}
                >
                  <option value="">Select verified study...</option>
                  {demoSamples.map((s, idx) => (
                    <option key={`${s.demo_filename}-${idx}`} value={s.demo_filename}>
                      {s.ground_truth_class} ({s.subtype}) — {s.patient_id}
                    </option>
                  ))}
                </select>
              </div>

              <div style={{ height: 1, backgroundColor: 'var(--border-subtle)' }} />

              {/* Backbone Model */}
              <div className="field-group">
                <label className="field-label" htmlFor="backbone-select">
                  <span>Model Backbone</span>
                </label>
                <select
                  id="backbone-select"
                  className="select-input"
                  value={selectedModelId}
                  onChange={(e) => handleModelChange(e.target.value)}
                >
                  {models.length > 0 ? (
                    models.map((m) => (
                      <option key={m.model_id} value={m.model_id}>
                        {m.display_name} (Cut {m.operating_cutoff.toFixed(3)})
                      </option>
                    ))
                  ) : (
                    <option value="densenet_unified">V2 Unified DenseNet-121 (Pediatric + Adult)</option>
                  )}
                </select>
              </div>

              {/* Cohort Threshold Routing */}
              <div className="field-group">
                <span className="field-label">Age Cohort Routing</span>
                <div className="segmented full">
                  <button
                    type="button"
                    className={`seg-btn ${cohort === 'auto' ? 'active' : ''}`}
                    onClick={() => handleCohortChange('auto')}
                  >
                    Auto
                  </button>
                  <button
                    type="button"
                    className={`seg-btn ${cohort === 'adult' ? 'active' : ''}`}
                    onClick={() => handleCohortChange('adult')}
                  >
                    Adult &ge;18
                  </button>
                  <button
                    type="button"
                    className={`seg-btn ${cohort === 'pediatric' ? 'active' : ''}`}
                    onClick={() => handleCohortChange('pediatric')}
                  >
                    Ped &lt;18
                  </button>
                </div>
              </div>

              {/* Runtime Execution */}
              <div className="field-group">
                <span className="field-label">
                  <span>Inference Engine</span>
                  <span style={{ color: 'var(--text-muted)', fontSize: '0.7rem' }}>FP32 Lossless</span>
                </span>
                <div className="segmented full">
                  <button
                    type="button"
                    className={`seg-btn ${runtime === 'onnx' ? 'active' : ''}`}
                    disabled={!onnxSupported}
                    onClick={() => handleRuntimeChange('onnx')}
                    title={onnxSupported ? 'ONNX FP32 Accelerated CPU Runtime' : 'ONNX export not available for this model'}
                  >
                    ONNX FP32
                  </button>
                  <button
                    type="button"
                    className={`seg-btn ${runtime === 'pytorch' ? 'active' : ''}`}
                    onClick={() => handleRuntimeChange('pytorch')}
                  >
                    PyTorch
                  </button>
                </div>
              </div>

              {/* 5-Pass TTA Switch */}
              <div className="field-group">
                <span className="field-label">5-Pass TTA Epistemic Uncertainty</span>
                <div className="segmented full">
                  <button
                    type="button"
                    className={`seg-btn ${enableTta ? 'active' : ''}`}
                    onClick={() => handleTtaToggle(true)}
                  >
                    Enabled (5 Views)
                  </button>
                  <button
                    type="button"
                    className={`seg-btn ${!enableTta ? 'active' : ''}`}
                    onClick={() => handleTtaToggle(false)}
                  >
                    Fast (1 View)
                  </button>
                </div>
              </div>

              {errorMsg && (
                <div className="alert-banner error">
                  <AlertCircle size={15} strokeWidth={2} style={{ flexShrink: 0, marginTop: 1 }} />
                  <span>{errorMsg}</span>
                </div>
              )}
            </div>
          </aside>

          {/* Center Canvas: High-Contrast PACS Viewport */}
          <section>
            <StudyViewport
              originalBase64={prediction?.original_image_base64}
              overlayBase64={prediction?.overlay_image_base64}
              heatmapBase64={prediction?.heatmap_base64}
              dicomMeta={prediction?.dicom_metadata}
              filename={selectedFilename}
              isLoading={isLoading}
              demoSamples={demoSamples}
              onQuickLoadDemo={handleQuickDemo}
              onTriggerFilePicker={() => singleInputRef.current?.click()}
            />
          </section>

          {/* Right Column: Quantitative Assessment & Sign-off */}
          <DiagnosticInspector
            prediction={prediction}
            filename={selectedFilename || 'uploaded_scan'}
            feedbackSummary={feedbackSummary}
            onFeedbackRecorded={setFeedbackSummary}
          />
        </div>
      ) : (
        /* Batch Radiology Worklist Mode */
        <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
          <div className="panel">
            <div className="panel-header" style={{ flexWrap: 'wrap' }}>
              <div className="panel-title">
                <ListOrdered size={15} strokeWidth={1.75} />
                <span>Priority Triage Worklist (Max {MAX_BATCH_SCANS} Scans)</span>
              </div>

              <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
                <div className="segmented" style={{ padding: 2 }}>
                  <button
                    type="button"
                    className="seg-btn"
                    style={{ padding: '4px 9px', fontSize: '0.73rem' }}
                    onClick={() => setMode('single')}
                  >
                    Single
                  </button>
                  <button
                    type="button"
                    className="seg-btn active"
                    style={{ padding: '4px 9px', fontSize: '0.73rem' }}
                    onClick={() => setMode('batch')}
                  >
                    Batch
                  </button>
                </div>

                <select
                  className="select-input"
                  style={{ width: 220, padding: '6px 9px' }}
                  value={selectedModelId}
                  onChange={(e) => handleModelChange(e.target.value)}
                >
                  {models.length > 0 ? (
                    models.map((m) => (
                      <option key={m.model_id} value={m.model_id}>
                        {m.display_name}
                      </option>
                    ))
                  ) : (
                    <option value="densenet_unified">V2 Unified DenseNet-121</option>
                  )}
                </select>

                <label className="btn">
                  <UploadCloud size={14} strokeWidth={1.75} />
                  <span>Select Scans ({batchFiles.length}/{MAX_BATCH_SCANS})</span>
                  <input
                    type="file"
                    multiple
                    accept="image/jpeg,image/png,.dcm,.dicom"
                    hidden
                    onChange={handleBatchPick}
                  />
                </label>

                <button
                  type="button"
                  className="btn btn-primary"
                  disabled={batchFiles.length === 0 || batchLoading}
                  onClick={runBatchTriage}
                >
                  <Play size={14} strokeWidth={2} />
                  <span>{batchLoading ? 'Scoring Batch...' : 'Run Priority Triage'}</span>
                </button>
              </div>
            </div>

            <div className="panel-body">
              <div
                style={{
                  display: 'flex',
                  justifyContent: 'space-between',
                  alignItems: 'center',
                  flexWrap: 'wrap',
                  gap: 10,
                  marginBottom: batchResponse ? 12 : 0,
                }}
              >
                <span style={{ fontSize: '0.8rem', color: 'var(--text-secondary)' }}>
                  Ranks elevated and uncertain scans to the top of the reading queue. Model output, requires radiologist
                  review.
                </span>

                {batchResponse && (
                  <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                    <span className="chip">Total: {batchResponse.count}</span>
                    <span className="chip danger">Pneumonia: {batchResponse.summary.pneumonia_count}</span>
                    <span className="chip warn">Uncertain: {batchResponse.summary.uncertain_count}</span>
                    <span className="chip ok">Normal: {batchResponse.summary.normal_count}</span>
                  </div>
                )}
              </div>

              {batchError && (
                <div className="alert-banner error" style={{ marginTop: 10 }}>
                  <AlertCircle size={15} strokeWidth={2} />
                  <span>{batchError}</span>
                </div>
              )}

              {batchResponse && (
                <div className="data-table-wrap">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Rank</th>
                        <th>Scan File</th>
                        <th>Triage Bucket</th>
                        <th>Calibrated Risk</th>
                        <th>Confidence Tier</th>
                        <th>Dominant Zone</th>
                        <th>Cohort</th>
                      </tr>
                    </thead>
                    <tbody>
                      {batchResponse.results.map((item) => {
                        const isSel =
                          selectedBatchItem?.worklist_rank === item.worklist_rank &&
                          selectedBatchItem?.filename === item.filename;
                        const chipCls =
                          item.triage_category === 'PNEUMONIA'
                            ? 'danger'
                            : item.triage_category === 'UNCERTAIN'
                            ? 'warn'
                            : 'ok';
                        return (
                          <tr
                            key={`${item.worklist_rank}-${item.filename}`}
                            className={`clickable ${isSel ? 'selected' : ''}`}
                            onClick={() => setSelectedBatchItem(item)}
                          >
                            <td className="mono" style={{ fontWeight: 700 }}>
                              #{item.worklist_rank}
                            </td>
                            <td style={{ fontWeight: 600 }}>{item.filename}</td>
                            <td>
                              <span className={`chip ${chipCls}`}>{item.triage_category}</span>
                            </td>
                            <td className="mono">
                              {(item.probability_mean * 100).toFixed(1)}% ± {(item.uncertainty_std * 100).toFixed(2)}%
                            </td>
                            <td>{item.confidence_tier}</td>
                            <td>{item.dominant_zone}</td>
                            <td className="mono">{item.cohort_used}</td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              )}

              {!batchResponse && !batchLoading && (
                <div
                  style={{
                    marginTop: 12,
                    padding: '28px 16px',
                    textAlign: 'center',
                    borderRadius: 10,
                    border: '1px dashed var(--border-subtle)',
                    color: 'var(--text-muted)',
                    fontSize: '0.82rem',
                  }}
                >
                  <Layers size={22} strokeWidth={1.6} style={{ marginBottom: 6 }} />
                  <div>Select up to {MAX_BATCH_SCANS} PNG, JPEG, or DICOM studies above to build a priority queue.</div>
                </div>
              )}
            </div>
          </div>

          {selectedBatchItem && (
            <div className="batch-detail-grid">
              <StudyViewport
                originalBase64={selectedBatchItem.original_image_base64}
                overlayBase64={selectedBatchItem.overlay_image_base64}
                heatmapBase64={selectedBatchItem.heatmap_base64}
                dicomMeta={selectedBatchItem.dicom_metadata}
                filename={`#${selectedBatchItem.worklist_rank} ${selectedBatchItem.filename}`}
              />
              <DiagnosticInspector
                prediction={selectedBatchItem}
                filename={selectedBatchItem.filename}
                titlePrefix={`Worklist #${selectedBatchItem.worklist_rank}`}
                feedbackSummary={feedbackSummary}
                onFeedbackRecorded={setFeedbackSummary}
              />
            </div>
          )}
        </div>
      )}
    </div>
  );
};
