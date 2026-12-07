import React, { useState, useEffect } from 'react';
import { ThemeProvider, CssBaseline, Box } from '@mui/material';
import { getAppTheme } from './theme';
import { Navbar } from './components/Navbar';
import { AnalyzePage } from './pages/AnalyzePage';
import { PerformancePage } from './pages/PerformancePage';
import { LimitationsPage } from './pages/LimitationsPage';

export const App: React.FC = () => {
  const [mode, setMode] = useState<'light' | 'dark'>('light');
  const [currentTab, setCurrentTab] = useState<number>(0);
  const [backendOnline, setBackendOnline] = useState<boolean>(false);

  // Poll backend health status
  useEffect(() => {
    const checkHealth = async () => {
      try {
        const res = await fetch('/health');
        if (res.ok) {
          const data = await res.json();
          setBackendOnline(data.status === 'healthy');
        } else {
          setBackendOnline(false);
        }
      } catch {
        setBackendOnline(false);
      }
    };

    checkHealth();
    const interval = setInterval(checkHealth, 10000);
    return () => clearInterval(interval);
  }, []);

  const handleToggleTheme = () => {
    setMode((prev) => (prev === 'light' ? 'dark' : 'light'));
  };

  const theme = getAppTheme(mode);

  return (
    <ThemeProvider theme={theme}>
      <CssBaseline />
      <Box sx={{ minHeight: '100vh', backgroundColor: 'background.default', display: 'flex', flexDirection: 'column' }}>
        <Navbar
          currentTab={currentTab}
          onTabChange={setCurrentTab}
          mode={mode}
          onToggleTheme={handleToggleTheme}
          backendOnline={backendOnline}
        />
        <Box component="main" sx={{ flex: 1, py: 3 }}>
          {currentTab === 0 && <AnalyzePage />}
          {currentTab === 1 && <PerformancePage />}
          {currentTab === 2 && <LimitationsPage />}
        </Box>
      </Box>
    </ThemeProvider>
  );
};

export default App;
