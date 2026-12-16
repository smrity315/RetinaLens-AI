import React from 'react';
import { Award } from 'lucide-react';

export default function MetricsBar() {
  const metrics = [
    { label: 'Test Accuracy', val: '83.06%' },
    { label: 'Kappa (QWK)', val: '0.9116' },
    { label: 'Macro F1', val: '0.6617' },
    { label: 'Referral Sensitivity', val: '93.4%' },
    { label: 'Referral Specificity', val: '91.7%' },
  ];

  return (
    <div style={{ marginBottom: '2.5rem' }}>
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', gap: '0.5rem', marginBottom: '0.75rem' }}>
        <Award size={14} color="#38bdf8" />
        <span style={{ fontSize: '0.75rem', textTransform: 'uppercase', letterSpacing: '0.08em', color: 'var(--text-muted)', fontWeight: 600 }}>
          EfficientNet-B3 · APTOS 2019 Test Set (Research Reference)
        </span>
      </div>
      <div className="metrics-bar">
        {metrics.map((m, idx) => (
          <div key={idx} className="metric-chip">
            <span className="metric-label">{m.label}</span>
            <span className="metric-val">{m.val}</span>
          </div>
        ))}
      </div>
    </div>
  );
}
