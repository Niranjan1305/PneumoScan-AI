import React from 'react';
import {
  AppBar,
  Toolbar,
  Typography,
  Box,
  Tabs,
  Tab,
  IconButton,
  Chip,
  useTheme,
} from '@mui/material';
import Brightness4Icon from '@mui/icons-material/Brightness4';
import Brightness7Icon from '@mui/icons-material/Brightness7';
import MonitorHeartIcon from '@mui/icons-material/MonitorHeart';
import AnalyticsIcon from '@mui/icons-material/Analytics';
import InfoOutlinedIcon from '@mui/icons-material/InfoOutlined';
import CheckCircleOutlineIcon from '@mui/icons-material/CheckCircleOutline';

interface NavbarProps {
  currentTab: number;
  onTabChange: (newTab: number) => void;
  mode: 'light' | 'dark';
  onToggleTheme: () => void;
  backendOnline: boolean;
}

export const Navbar: React.FC<NavbarProps> = ({
  currentTab,
  onTabChange,
  mode,
  onToggleTheme,
  backendOnline,
}) => {
  const theme = useTheme();

  return (
    <AppBar
      position="sticky"
      elevation={0}
      sx={{
        backgroundColor: theme.palette.background.paper,
        borderBottom: `1px solid ${theme.palette.divider}`,
        color: theme.palette.text.primary,
      }}
    >
      <Toolbar sx={{ justifyContent: 'space-between', px: { xs: 2, md: 4 } }}>
        {/* Brand Logo & Title */}
        <Box sx={{ display: 'flex', alignItems: 'center', gap: 1.5 }}>
          <Box
            sx={{
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              width: 40,
              height: 40,
              borderRadius: 2.5,
              backgroundColor: theme.palette.primary.main,
              color: '#fff',
            }}
          >
            <MonitorHeartIcon />
          </Box>
          <Box>
            <Typography variant="h6" sx={{ fontWeight: 800, lineHeight: 1.1 }}>
              PneumoScan <span style={{ color: theme.palette.primary.main }}>AI</span>
            </Typography>
            <Typography variant="caption" sx={{ color: theme.palette.text.secondary }}>
              Dual-Cohort Chest Radiograph Decision Support
            </Typography>
          </Box>
        </Box>

        {/* Navigation Tabs */}
        <Tabs
          value={currentTab}
          onChange={(_, val) => onTabChange(val)}
          textColor="primary"
          indicatorColor="primary"
          sx={{
            minHeight: 48,
            '& .MuiTab-root': {
              minHeight: 48,
              fontSize: '0.9rem',
              fontWeight: 600,
              textTransform: 'none',
              px: 2.5,
            },
          }}
        >
          <Tab icon={<MonitorHeartIcon fontSize="small" />} iconPosition="start" label="Analyze" />
          <Tab icon={<AnalyticsIcon fontSize="small" />} iconPosition="start" label="Performance" />
          <Tab icon={<InfoOutlinedIcon fontSize="small" />} iconPosition="start" label="Limitations" />
        </Tabs>

        {/* System Status & Theme Toggle */}
        <Box sx={{ display: 'flex', alignItems: 'center', gap: 2 }}>
          <Chip
            size="small"
            icon={<CheckCircleOutlineIcon style={{ color: backendOnline ? '#2E7D32' : '#D32F2F' }} />}
            label={backendOnline ? 'Engine Online' : 'Connecting...'}
            sx={{
              backgroundColor: backendOnline
                ? mode === 'light' ? '#E8F5E9' : 'rgba(46, 125, 50, 0.2)'
                : mode === 'light' ? '#FFEBEE' : 'rgba(211, 47, 47, 0.2)',
              color: backendOnline ? '#2E7D32' : '#D32F2F',
              fontWeight: 600,
            }}
          />
          <IconButton onClick={onToggleTheme} color="inherit" size="small">
            {mode === 'dark' ? <Brightness7Icon /> : <Brightness4Icon />}
          </IconButton>
        </Box>
      </Toolbar>
    </AppBar>
  );
};
