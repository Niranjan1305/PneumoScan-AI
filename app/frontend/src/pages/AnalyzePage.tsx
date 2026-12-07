import React, { useState, useEffect } from 'react';
import {
  Box,
  Card,
  CardContent,
  Typography,
  Button,
  Grid,
  CircularProgress,
  Chip,
  LinearProgress,
  Stack,
  Divider,
  MenuItem,
  Select,
  FormControl,
  InputLabel,
  Paper,
} from '@mui/material';
import CloudUploadIcon from '@mui/icons-material/CloudUpload';
import CheckCircleIcon from '@mui/icons-material/CheckCircle';
import WarningIcon from '@mui/icons-material/Warning';
import ScienceIcon from '@mui/icons-material/Science';
import { DisclaimerBanner } from '../components/DisclaimerBanner';
import { ImageCompareSlider } from '../components/ImageCompareSlider';

interface DemoSample {
  demo_filename: string;
  ground_truth_class: string;
  subtype: string;
  patient_id: string;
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
}

export const AnalyzePage: React.FC = () => {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [isLoading, setIsLoading] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [prediction, setPrediction] = useState<PredictionResponse | null>(null);

  const [demoSamples, setDemoSamples] = useState<DemoSample[]>([]);
  const [selectedDemo, setSelectedDemo] = useState<string>('');

  // Fetch demo samples manifest on mount
  useEffect(() => {
    fetch('/demo-samples')
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => {
        if (data && data.samples) {
          setDemoSamples(data.samples);
        }
      })
      .catch(() => {});
  }, []);

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      const file = e.target.files[0];
      setSelectedFile(file);
      setSelectedDemo('');
      setErrorMsg(null);
      setPreviewUrl(URL.createObjectURL(file));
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
      setPreviewUrl(URL.createObjectURL(file));
      await runPrediction(file);
    } catch (err: any) {
      setErrorMsg(err.message || 'Error loading demo sample');
      setIsLoading(false);
    }
  };

  const runPrediction = async (fileToUpload: File) => {
    setIsLoading(true);
    setErrorMsg(null);
    const formData = new FormData();
    formData.append('file', fileToUpload);

    try {
      const res = await fetch('/predict', {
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

  return (
    <Box sx={{ maxWidth: 1280, mx: 'auto', p: { xs: 2, md: 3 } }}>
      <DisclaimerBanner />

      <Grid container spacing={3}>
        {/* Left Column: Upload & Demo Picker */}
        <Grid item xs={12} md={4}>
          <Card sx={{ height: '100%', display: 'flex', flexDirection: 'column' }}>
            <CardContent sx={{ flex: 1, p: 3 }}>
              <Typography variant="h6" sx={{ fontWeight: 700, mb: 0.5 }}>
                Input Radiograph
              </Typography>
              <Typography variant="body2" color="text.secondary" sx={{ mb: 2.5 }}>
                Upload JPEG/PNG chest radiograph (&lt;15MB) or select a verified cohort sample.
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
                  borderRadius: 3,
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
                <CloudUploadIcon sx={{ fontSize: 44, color: 'primary.main', mb: 1 }} />
                <Typography variant="subtitle2" sx={{ fontWeight: 600 }}>
                  Click or drag image here
                </Typography>
                <Typography variant="caption" color="text.secondary">
                  JPEG, PNG, DICOM (experimental)
                </Typography>
              </Paper>

              <Divider sx={{ my: 2 }}>
                <Typography variant="caption" color="text.secondary">
                  OR TEST DEMO COHORT
                </Typography>
              </Divider>

              {/* Demo Sample Dropdown */}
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

              {/* Quick Preset Buttons */}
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
                    Processing in-memory & computing Grad-CAM++ saliency...
                  </Typography>
                </Box>
              )}

              {errorMsg && (
                <Paper
                  elevation={0}
                  sx={{
                    p: 2,
                    borderRadius: 2,
                    backgroundColor: (t) => (t.palette.mode === 'light' ? '#FEE2E2' : '#7F1D1D'),
                    color: (t) => (t.palette.mode === 'light' ? '#991B1B' : '#FCA5A5'),
                  }}
                >
                  <Typography variant="caption" sx={{ fontWeight: 600 }}>
                    {errorMsg}
                  </Typography>
                </Paper>
              )}
            </CardContent>
          </Card>
        </Grid>

        {/* Right Column: Interactive Visualizer & Saliency Triage */}
        <Grid item xs={12} md={8}>
          {prediction ? (
            <Card sx={{ p: 3 }}>
              {/* Triage Status Banner */}
              <Stack
                direction={{ xs: 'column', sm: 'row' }}
                justifyContent="space-between"
                alignItems={{ xs: 'flex-start', sm: 'center' }}
                spacing={2}
                sx={{ mb: 2.5 }}
              >
                <Box>
                  <Chip
                    icon={
                      prediction.tier === 'ELEVATED_SCORE' ? (
                        <WarningIcon fontSize="small" />
                      ) : (
                        <CheckCircleIcon fontSize="small" />
                      )
                    }
                    label={
                      prediction.tier === 'ELEVATED_SCORE'
                        ? 'Elevated Probability Score'
                        : 'Low Probability Score'
                    }
                    sx={{
                      backgroundColor: prediction.color,
                      color: '#fff',
                      fontWeight: 700,
                      fontSize: '0.875rem',
                      py: 2,
                      px: 1,
                    }}
                  />
                  <Typography variant="caption" sx={{ display: 'block', mt: 0.5, color: 'text.secondary' }}>
                    {prediction.operating_band_display} | Operating Cutoff: {prediction.operating_threshold.toFixed(4)}
                  </Typography>
                </Box>

                <Box sx={{ textAlign: { xs: 'left', sm: 'right' } }}>
                  <Typography variant="h4" sx={{ fontWeight: 800, color: prediction.color }}>
                    {(prediction.probability * 100).toFixed(1)}%
                  </Typography>
                  <Typography variant="caption" color="text.secondary">
                    Pneumonia Probability Score
                  </Typography>
                </Box>
              </Stack>

              {/* Calibrated Probability Bar with Cutoff Indicator */}
              <Box sx={{ mb: 3 }}>
                <Box sx={{ display: 'flex', justifyContent: 'space-between', mb: 0.5 }}>
                  <Typography variant="caption" color="text.secondary">
                    0.0 (Normal)
                  </Typography>
                  <Typography variant="caption" sx={{ fontWeight: 700, color: 'primary.main' }}>
                    Operating Cutoff: {(prediction.operating_threshold * 100).toFixed(1)}%
                  </Typography>
                  <Typography variant="caption" color="text.secondary">
                    1.0 (Pneumonia)
                  </Typography>
                </Box>
                <Box sx={{ position: 'relative', width: '100%', height: 12 }}>
                  <LinearProgress
                    variant="determinate"
                    value={prediction.probability * 100}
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
                  {/* Cutoff Marker */}
                  <Box
                    sx={{
                      position: 'absolute',
                      top: -4,
                      left: `${prediction.operating_threshold * 100}%`,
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

              {/* Recommendation Note */}
              <Paper
                elevation={0}
                sx={{
                  p: 2,
                  mb: 3,
                  borderRadius: 2.5,
                  backgroundColor: (t) =>
                    t.palette.mode === 'light' ? 'rgba(15, 23, 42, 0.03)' : 'rgba(255, 255, 255, 0.04)',
                  border: '1px solid',
                  borderColor: 'divider',
                }}
              >
                <Typography variant="body2" sx={{ lineHeight: 1.5 }}>
                  <strong>Model Triage Output:</strong> {prediction.recommendation}
                </Typography>
              </Paper>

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
              }}
            >
              <Box sx={{ maxWidth: 400 }}>
                <ScienceIcon sx={{ fontSize: 60, color: 'text.secondary', opacity: 0.4, mb: 2 }} />
                <Typography variant="h6" sx={{ fontWeight: 700, mb: 1 }}>
                  No Radiograph Loaded
                </Typography>
                <Typography variant="body2" color="text.secondary">
                  Upload a chest X-ray image or click one of the cohort demo cases on the left to view
                  calibrated probability scores and Grad-CAM++ feature overlays.
                </Typography>
              </Box>
            </Card>
          )}
        </Grid>
      </Grid>
    </Box>
  );
};
