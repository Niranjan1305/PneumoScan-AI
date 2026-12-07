import React, { useState, useRef, useCallback } from 'react';
import { Box, Typography, ButtonGroup, Button, Slider, Paper, Stack } from '@mui/material';
import CompareIcon from '@mui/icons-material/Compare';
import VisibilityIcon from '@mui/icons-material/Visibility';
import LayersIcon from '@mui/icons-material/Layers';
import WhatshotIcon from '@mui/icons-material/Whatshot';

interface ImageCompareSliderProps {
  originalBase64: string;
  overlayBase64: string;
  heatmapBase64?: string;
}

export const ImageCompareSlider: React.FC<ImageCompareSliderProps> = ({
  originalBase64,
  overlayBase64,
  heatmapBase64,
}) => {
  const [viewMode, setViewMode] = useState<'slider' | 'sideBySide' | 'original' | 'overlay' | 'heatmap'>('slider');
  const [sliderPos, setSliderPos] = useState<number>(50); // percentage 0-100
  const [opacity, setOpacity] = useState<number>(70);
  const containerRef = useRef<HTMLDivElement>(null);
  const isDragging = useRef<boolean>(false);

  const handlePointerDown = () => {
    isDragging.current = true;
  };

  const handlePointerUp = () => {
    isDragging.current = false;
  };

  const handlePointerMove = useCallback((e: React.PointerEvent<HTMLDivElement>) => {
    if (!isDragging.current || !containerRef.current) return;
    const rect = containerRef.current.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const pct = Math.max(0, Math.min(100, (x / rect.width) * 100));
    setSliderPos(pct);
  }, []);

  const origSrc = `data:image/png;base64,${originalBase64}`;
  const overSrc = `data:image/png;base64,${overlayBase64}`;
  const heatSrc = heatmapBase64 ? `data:image/png;base64,${heatmapBase64}` : '';

  return (
    <Box sx={{ width: '100%' }}>
      {/* Controls Bar */}
      <Stack
        direction={{ xs: 'column', sm: 'row' }}
        justifyContent="space-between"
        alignItems="center"
        spacing={2}
        sx={{ mb: 2 }}
      >
        <ButtonGroup size="small" variant="outlined">
          <Button
            variant={viewMode === 'slider' ? 'contained' : 'outlined'}
            onClick={() => setViewMode('slider')}
            startIcon={<CompareIcon />}
          >
            Split Slider
          </Button>
          <Button
            variant={viewMode === 'sideBySide' ? 'contained' : 'outlined'}
            onClick={() => setViewMode('sideBySide')}
          >
            Side by Side
          </Button>
          <Button
            variant={viewMode === 'overlay' ? 'contained' : 'outlined'}
            onClick={() => setViewMode('overlay')}
            startIcon={<LayersIcon />}
          >
            Overlay
          </Button>
          <Button
            variant={viewMode === 'heatmap' ? 'contained' : 'outlined'}
            onClick={() => setViewMode('heatmap')}
            startIcon={<WhatshotIcon />}
          >
            Heatmap
          </Button>
          <Button
            variant={viewMode === 'original' ? 'contained' : 'outlined'}
            onClick={() => setViewMode('original')}
            startIcon={<VisibilityIcon />}
          >
            Original
          </Button>
        </ButtonGroup>

        {viewMode === 'overlay' && (
          <Box sx={{ width: 180, display: 'flex', alignItems: 'center', gap: 1 }}>
            <Typography variant="caption" sx={{ minWidth: 65 }}>
              Heatmap: {opacity}%
            </Typography>
            <Slider
              size="small"
              value={opacity}
              onChange={(_, val) => setOpacity(val as number)}
              min={10}
              max={100}
            />
          </Box>
        )}
      </Stack>

      {/* Main Visualizer Canvas */}
      {viewMode === 'slider' && (
        <Paper
          ref={containerRef}
          onPointerDown={handlePointerDown}
          onPointerUp={handlePointerUp}
          onPointerMove={handlePointerMove}
          onPointerLeave={handlePointerUp}
          elevation={0}
          sx={{
            position: 'relative',
            width: '100%',
            aspectRatio: '1 / 1',
            maxHeight: 520,
            overflow: 'hidden',
            borderRadius: 3,
            border: '1px solid',
            borderColor: 'divider',
            cursor: 'ew-resize',
            userSelect: 'none',
            touchAction: 'none',
          }}
        >
          {/* Base Layer: Grad-CAM++ Overlay */}
          <Box
            component="img"
            src={overSrc}
            alt="Grad-CAM++ Overlay"
            sx={{
              position: 'absolute',
              top: 0,
              left: 0,
              width: '100%',
              height: '100%',
              objectFit: 'contain',
              backgroundColor: '#000',
            }}
          />

          {/* Top Layer: Original Radiograph (Clipped by slider position) */}
          <Box
            sx={{
              position: 'absolute',
              top: 0,
              left: 0,
              width: `${sliderPos}%`,
              height: '100%',
              overflow: 'hidden',
              borderRight: '2px solid #fff',
              boxShadow: '2px 0 8px rgba(0,0,0,0.5)',
            }}
          >
            <Box
              component="img"
              src={origSrc}
              alt="Original Radiograph"
              sx={{
                width: containerRef.current ? containerRef.current.clientWidth : '100%',
                height: '100%',
                objectFit: 'contain',
                backgroundColor: '#000',
              }}
            />
          </Box>

          {/* Slider Handle Badge */}
          <Box
            sx={{
              position: 'absolute',
              top: '50%',
              left: `${sliderPos}%`,
              transform: 'translate(-50%, -50%)',
              width: 36,
              height: 36,
              borderRadius: '50%',
              backgroundColor: '#fff',
              color: '#0F172A',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              boxShadow: '0 2px 10px rgba(0,0,0,0.4)',
              pointerEvents: 'none',
              zIndex: 10,
            }}
          >
            <CompareIcon fontSize="small" />
          </Box>

          {/* Labels on Canvas */}
          <Box
            sx={{
              position: 'absolute',
              bottom: 12,
              left: 12,
              backgroundColor: 'rgba(0,0,0,0.65)',
              color: '#fff',
              px: 1.5,
              py: 0.5,
              borderRadius: 1.5,
              fontSize: '0.75rem',
              fontWeight: 600,
            }}
          >
            Original
          </Box>
          <Box
            sx={{
              position: 'absolute',
              bottom: 12,
              right: 12,
              backgroundColor: 'rgba(0,0,0,0.65)',
              color: '#fff',
              px: 1.5,
              py: 0.5,
              borderRadius: 1.5,
              fontSize: '0.75rem',
              fontWeight: 600,
            }}
          >
            Grad-CAM++ Saliency
          </Box>
        </Paper>
      )}

      {viewMode === 'sideBySide' && (
        <Stack direction={{ xs: 'column', md: 'row' }} spacing={2}>
          <Paper
            elevation={0}
            sx={{
              flex: 1,
              p: 1.5,
              borderRadius: 3,
              border: '1px solid',
              borderColor: 'divider',
              backgroundColor: '#000',
            }}
          >
            <Typography variant="caption" sx={{ color: '#94A3B8', fontWeight: 600, mb: 1, display: 'block' }}>
              Original Radiograph
            </Typography>
            <Box component="img" src={origSrc} alt="Original" sx={{ width: '100%', height: 'auto', borderRadius: 2 }} />
          </Paper>
          <Paper
            elevation={0}
            sx={{
              flex: 1,
              p: 1.5,
              borderRadius: 3,
              border: '1px solid',
              borderColor: 'divider',
              backgroundColor: '#000',
            }}
          >
            <Typography variant="caption" sx={{ color: '#94A3B8', fontWeight: 600, mb: 1, display: 'block' }}>
              Grad-CAM++ Saliency Map
            </Typography>
            <Box component="img" src={overSrc} alt="Overlay" sx={{ width: '100%', height: 'auto', borderRadius: 2 }} />
          </Paper>
        </Stack>
      )}

      {viewMode === 'original' && (
        <Paper elevation={0} sx={{ p: 2, borderRadius: 3, backgroundColor: '#000', textAlign: 'center' }}>
          <Box component="img" src={origSrc} alt="Original" sx={{ maxWidth: '100%', maxHeight: 520, borderRadius: 2 }} />
        </Paper>
      )}

      {viewMode === 'overlay' && (
        <Paper elevation={0} sx={{ p: 2, borderRadius: 3, backgroundColor: '#000', textAlign: 'center' }}>
          <Box component="img" src={overSrc} alt="Overlay" sx={{ maxWidth: '100%', maxHeight: 520, borderRadius: 2 }} />
        </Paper>
      )}

      {viewMode === 'heatmap' && (
        <Paper elevation={0} sx={{ p: 2, borderRadius: 3, backgroundColor: '#000', textAlign: 'center' }}>
          <Box component="img" src={heatSrc || overSrc} alt="Heatmap" sx={{ maxWidth: '100%', maxHeight: 520, borderRadius: 2 }} />
        </Paper>
      )}
    </Box>
  );
};
