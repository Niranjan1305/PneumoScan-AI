import React from 'react';
import { Alert, AlertTitle, Box, Typography } from '@mui/material';
import WarningAmberIcon from '@mui/icons-material/WarningAmber';

export const DisclaimerBanner: React.FC = () => {
  return (
    <Box sx={{ mb: 3 }}>
      <Alert
        severity="info"
        icon={<WarningAmberIcon fontSize="inherit" color="info" />}
        sx={{
          borderRadius: 3,
          backgroundColor: (theme) =>
            theme.palette.mode === 'light' ? '#EFF6FF' : 'rgba(30, 58, 138, 0.25)',
          border: '1px solid',
          borderColor: (theme) =>
            theme.palette.mode === 'light' ? '#BFDBFE' : '#1E3A8A',
          color: (theme) =>
            theme.palette.mode === 'light' ? '#1E3A8A' : '#93C5FD',
        }}
      >
        <AlertTitle sx={{ fontWeight: 700, fontSize: '0.95rem' }}>
          Diagnostic Decision Support Disclaimer (Not Autonomous AI)
        </AlertTitle>
        <Typography variant="body2" sx={{ lineHeight: 1.5 }}>
          <strong>Model output, requires radiologist review.</strong> PneumoScan AI is calibrated
          as an investigational screening prioritization tool trained on pediatric and adult chest radiographs.
          It does not provide definitive medical diagnoses, exclude pathology, or substitute for formal
          examination by a board-certified radiologist.
        </Typography>
      </Alert>
    </Box>
  );
};
