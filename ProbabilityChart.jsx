import React from 'react';
import { BarChart3 } from 'lucide-react';

const CLASS_CONFIG = [
  { key: 'No DR', color: 'var(--dr-class-0)' },
  { key: 'Mild DR', color: 'var(--dr-class-1)' },
  { key: 'Moderate DR', color: 'var(--dr-class-2)' },
  { key: 'Severe DR', color: 'var(--dr-class-3)' },
  { key: 'Proliferative DR', color: 'var(--dr-class-4)' },
];

export default function ProbabilityChart({ classProbabilities, predictedClass }) {
  if (!classProbabilities) return null;

  return (
    <div className="glass-card">
      <div className="card-header-bar">
        <div className="card-title-group">
          <BarChart3 className="card-icon" size={20} />
          <h3 className="card-title">Class Probability Distribution</h3>
        </div>
        <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)', fontFamily: 'var(--font-mono)' }}>
          Softmax · EfficientNet-B3
        </span>
      </div>

      <div className="chart-container">
        {CLASS_CONFIG.map((item, index) => {
          const prob = classProbabilities[item.key] ?? 0;
          const percentage = (prob * 100).toFixed(1);
          const isHighest = index === predictedClass;

          return (
            <div key={item.key} className="prob-row">
              <div className="prob-labels">
                <span className="prob-name" style={{ color: isHighest ? '#ffffff' : 'var(--text-secondary)', fontWeight: isHighest ? 600 : 500 }}>
                  {item.key}
                </span>
                <span className="prob-val" style={{ color: isHighest ? item.color : 'var(--text-main)' }}>
                  {percentage}%
                </span>
              </div>
              <div className="prob-bar-bg">
                <div
                  className="prob-bar-fill"
                  style={{
                    width: `${Math.max(Number(percentage), 1.5)}%`,
                    backgroundColor: item.color,
                    boxShadow: isHighest ? `0 0 10px ${item.color}` : 'none',
                  }}
                />
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
