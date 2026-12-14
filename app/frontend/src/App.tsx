import React, { useEffect, useState } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import { Navbar } from './components/Navbar';
import { AnalyzePage } from './pages/AnalyzePage';
import { PerformancePage } from './pages/PerformancePage';
import { LimitationsPage } from './pages/LimitationsPage';

export const App: React.FC = () => {
  const [mode, setMode] = useState<'light' | 'dark'>('dark');
  const [currentTab, setCurrentTab] = useState<number>(0);
  const [backendOnline, setBackendOnline] = useState<boolean>(false);
  const [activeModel, setActiveModel] = useState<string>('');

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', mode);
  }, [mode]);

  useEffect(() => {
    const checkHealth = async () => {
      try {
        const res = await fetch('/health');
        if (res.ok) {
          const data = await res.json();
          setBackendOnline(data.status === 'healthy');
          if (data.default_model_id) {
            setActiveModel(data.default_model_id);
          }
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

  return (
    <div className="app-shell">
      <Navbar
        currentTab={currentTab}
        onTabChange={setCurrentTab}
        mode={mode}
        onToggleTheme={() => setMode((prev) => (prev === 'light' ? 'dark' : 'light'))}
        backendOnline={backendOnline}
        activeModel={activeModel}
      />
      <main className="workspace-main">
        <AnimatePresence mode="wait">
          <motion.div
            key={currentTab}
            initial={{ opacity: 0, transform: 'translateY(6px)' }}
            animate={{ opacity: 1, transform: 'translateY(0px)' }}
            exit={{ opacity: 0, transform: 'translateY(-4px)' }}
            transition={{ duration: 0.16, ease: [0.23, 1, 0.32, 1] }}
          >
            {currentTab === 0 && <AnalyzePage />}
            {currentTab === 1 && <PerformancePage />}
            {currentTab === 2 && <LimitationsPage />}
          </motion.div>
        </AnimatePresence>
      </main>
    </div>
  );
};

export default App;
