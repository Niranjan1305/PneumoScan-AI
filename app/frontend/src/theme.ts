import { createTheme } from '@mui/material/styles';

export const getAppTheme = (mode: 'light' | 'dark') =>
  createTheme({
    palette: {
      mode,
      primary: {
        main: '#1976D2', // Medical Blue
        light: '#42A5F5',
        dark: '#1565C0',
        contrastText: '#ffffff',
      },
      secondary: {
        main: '#0288D1', // Deep Cyan / Teal Blue
        light: '#03A9F4',
        dark: '#01579B',
      },
      success: {
        main: '#2E7D32', // Clinical Normal Green
        light: '#4CAF50',
        dark: '#1B5E20',
      },
      error: {
        main: '#D32F2F', // Elevated Score Red
        light: '#EF5350',
        dark: '#C62828',
      },
      warning: {
        main: '#ED6C02',
        light: '#FF9800',
        dark: '#E65100',
      },
      background: {
        default: mode === 'light' ? '#F8FAFC' : '#0B1120',
        paper: mode === 'light' ? '#FFFFFF' : '#1E293B',
      },
      text: {
        primary: mode === 'light' ? '#0F172A' : '#F1F5F9',
        secondary: mode === 'light' ? '#475569' : '#94A3B8',
      },
    },
    typography: {
      fontFamily: '"Plus Jakarta Sans", "Roboto", "Helvetica", "Arial", sans-serif',
      h4: {
        fontWeight: 700,
        letterSpacing: '-0.02em',
      },
      h5: {
        fontWeight: 600,
        letterSpacing: '-0.01em',
      },
      h6: {
        fontWeight: 600,
      },
      subtitle1: {
        color: mode === 'light' ? '#475569' : '#94A3B8',
      },
      button: {
        textTransform: 'none',
        fontWeight: 600,
      },
    },
    shape: {
      borderRadius: 16, // Material 3 rounded cards
    },
    components: {
      MuiCard: {
        styleOverrides: {
          root: {
            borderRadius: 16,
            boxShadow:
              mode === 'light'
                ? '0 4px 20px -2px rgba(15, 23, 42, 0.08)'
                : '0 4px 20px -2px rgba(0, 0, 0, 0.4)',
            border: `1px solid ${mode === 'light' ? '#E2E8F0' : '#334155'}`,
            backgroundImage: 'none',
          },
        },
      },
      MuiButton: {
        styleOverrides: {
          root: {
            borderRadius: 12,
            padding: '8px 20px',
            boxShadow: 'none',
            '&:hover': {
              boxShadow: '0 4px 12px rgba(25, 118, 210, 0.25)',
            },
          },
        },
      },
      MuiChip: {
        styleOverrides: {
          root: {
            borderRadius: 8,
            fontWeight: 600,
          },
        },
      },
    },
  });
