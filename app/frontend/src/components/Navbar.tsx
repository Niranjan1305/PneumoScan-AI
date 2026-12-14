import React from 'react';
import {
  Activity,
  BarChart3,
  Moon,
  ShieldCheck,
  Stethoscope,
  Sun,
} from 'lucide-react';

interface NavbarProps {
  currentTab: number;
  onTabChange: (newTab: number) => void;
  mode: 'light' | 'dark';
  onToggleTheme: () => void;
  backendOnline: boolean;
  activeModel?: string;
}

export const Navbar: React.FC<NavbarProps> = ({
  currentTab,
  onTabChange,
  mode,
  onToggleTheme,
  backendOnline,
  activeModel,
}) => {
  return (
    <header className="topbar">
      {/* Brand */}
      <div className="brand-cluster">
        <div className="brand-mark" aria-hidden="true">
          <svg
            width="18"
            height="18"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="2"
            strokeLinecap="round"
            strokeLinejoin="round"
          >
            <rect x="3" y="3" width="18" height="18" rx="4" />
            <path d="M8 8v8M16 8v8M12 6v12" />
          </svg>
        </div>
        <div>
          <div className="brand-title">
            PneumoScan <span style={{ color: 'var(--accent)' }}>AI</span>
          </div>
          <div className="brand-sub">
            <span>Chest Triage Workstation</span>
            <span className="mono" style={{ fontSize: '0.68rem', color: 'var(--text-secondary)' }}>
              v3.0
            </span>
          </div>
        </div>
      </div>

      {/* Primary Workspace Switcher */}
      <nav className="segmented" aria-label="Primary workspaces">
        <button
          type="button"
          className={`seg-btn ${currentTab === 0 ? 'active' : ''}`}
          onClick={() => onTabChange(0)}
        >
          <Stethoscope size={15} strokeWidth={1.75} />
          <span>Diagnostic Console</span>
        </button>
        <button
          type="button"
          className={`seg-btn ${currentTab === 1 ? 'active' : ''}`}
          onClick={() => onTabChange(1)}
        >
          <BarChart3 size={15} strokeWidth={1.75} />
          <span>Clinical Benchmarks</span>
        </button>
        <button
          type="button"
          className={`seg-btn ${currentTab === 2 ? 'active' : ''}`}
          onClick={() => onTabChange(2)}
        >
          <ShieldCheck size={15} strokeWidth={1.75} />
          <span>Governance &amp; Audit</span>
        </button>
      </nav>

      {/* Right Telemetry & Safety Strip */}
      <div className="topbar-right">
        <div className="safety-pill" title="Mandatory clinical guardrail">
          <Activity size={13} strokeWidth={2} />
          <span>Model output, requires radiologist review</span>
        </div>

        <div className="status-pill" title={activeModel ? `Default backbone: ${activeModel}` : 'Inference API status'}>
          <span className={`status-dot ${backendOnline ? 'online' : 'offline'}`} />
          <span>{backendOnline ? 'API Ready' : 'Connecting'}</span>
        </div>

        <button
          type="button"
          className="icon-btn"
          onClick={onToggleTheme}
          title={mode === 'dark' ? 'Switch to Daylight Mode' : 'Switch to PACS Dark Room Mode'}
          aria-label="Toggle color theme"
        >
          {mode === 'dark' ? <Sun size={15} strokeWidth={1.75} /> : <Moon size={15} strokeWidth={1.75} />}
        </button>
      </div>
    </header>
  );
};
