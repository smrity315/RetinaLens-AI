import React from 'react';
import { Eye, Info, HelpCircle, Activity } from 'lucide-react';

export default function Header({ backendStatus, onOpenAbout, onOpenHowItWorks }) {
  const getStatusBadge = () => {
    if (backendStatus.status === 'ok') {
      return (
        <div className="status-pill" title="Backend operational and both models loaded">
          <span className="status-dot online"></span>
          <span>Model Ready</span>
        </div>
      );
    }
    if (backendStatus.status === 'degraded') {
      return (
        <div className="status-pill" title="Backend online, but model weights are pending in backend/models/">
          <span className="status-dot degraded"></span>
          <span>Model Pending</span>
        </div>
      );
    }
    return (
      <div className="status-pill" title="Cannot connect to FastAPI backend server">
        <span className="status-dot offline"></span>
        <span>Backend Offline</span>
      </div>
    );
  };

  return (
    <header className="site-header">
      <div className="header-inner">
        <div className="brand-wrapper" onClick={() => window.scrollTo({ top: 0, behavior: 'smooth' })}>
          <div className="brand-icon">
            <Eye size={22} />
          </div>
          <div>
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
              <span className="brand-name">FUNDUS AI</span>
              <span className="brand-tag">Research</span>
            </div>
          </div>
        </div>

        <div className="nav-actions">
          <button className="nav-btn" onClick={onOpenHowItWorks}>
            <HelpCircle size={16} />
            <span>How It Works</span>
          </button>
          <button className="nav-btn" onClick={onOpenAbout}>
            <Info size={16} />
            <span>Architecture</span>
          </button>
          {getStatusBadge()}
        </div>
      </div>
    </header>
  );
}
