export interface DemoSample {
  demo_filename: string;
  ground_truth_class: string;
  subtype: string;
  patient_id: string;
  file_size?: number;
}

export interface RegisteredModel {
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

export interface DicomMetadata {
  patient_age_raw: string | null;
  patient_age_years: number | null;
  patient_sex: string | null;
  view_position: string | null;
  modality: string | null;
  photometric_interpretation: string;
  inferred_cohort: string | null;
  phi_stripped: boolean;
}

export interface PredictionResponse {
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

export interface BatchItem extends PredictionResponse {
  filename: string;
  priority_bucket: number;
  triage_category: 'PNEUMONIA' | 'UNCERTAIN' | 'NORMAL';
  worklist_rank: number;
}

export interface BatchResponse {
  model_id: string;
  cohort_requested: string;
  tta_enabled: boolean;
  runtime_requested?: string;
  count: number;
  summary: {
    pneumonia_count: number;
    uncertain_count: number;
    normal_count: number;
  };
  disclaimer: string;
  results: BatchItem[];
}

export interface AuditEntry {
  id: number;
  scan_id: string;
  created_at: string;
  filename: string;
  model_id: string;
  cohort: string;
  predicted_label: string;
  probability: number;
  confidence_tier?: string;
  dominant_zone?: string;
  clinician_verdict: 'confirmed_ai' | 'false_positive' | 'false_negative' | 'uncertain_escalated';
  corrected_label: string;
  radiologist_notes?: string;
}

export interface FeedbackSummary {
  total_reviewed: number;
  confirmed_ai_count: number;
  false_positive_count: number;
  false_negative_count: number;
  uncertain_escalated_count: number;
  agreement_rate: number | null;
  agreement_rate_pct: number | null;
  recent_entries?: AuditEntry[];
  disclaimer?: string;
}

export interface HealthStatus {
  status: string;
  model_loaded?: string;
  default_model_id?: string;
  registered_models?: string[];
  device?: string;
}
