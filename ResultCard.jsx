import React from 'react';
import { Activity, CheckCircle2, AlertTriangle } from 'lucide-react';

const DR_STAGES = [
  { id: 0, key: 'No DR', label: 'No DR', color: 'var(--dr-class-0)' },
  { id: 1, key: 'Mild DR', label: 'Mild', color: 'var(--dr-class-1)' },
  { id: 2, key: 'Moderate DR', label: 'Moderate', color: 'var(--dr-class-2)' },
  { id: 3, key: 'Severe DR', label: 'Severe', color: 'var(--dr-class-3)' },
  { id: 4, key: 'Proliferative DR', label: 'Proliferative', color: 'var(--dr-class-4)' },
];

export default function ResultCard({ result }) {
  if (!result) return null;

  const { predicted_class, grade, confidence, screening } = result;
  const currentStage = DR_STAGES.find((s) => s.id === predicted_class) || DR_STAGES[0];
  const confidencePercent = Math.round(confidence * 100);

  return (
    <div className="prediction-hero-box">
      <div className="prediction-pretitle">
        Educational / Research Evaluation
      </div>

      <div className="prediction-main-row">
        <div>
          <span style={{ fontSize: '0.9rem', color: 'var(--text-secondary)', display: 'block', marginBottom: '0.25rem' }}>
            AI Prediction
          </span>
          <span className="prediction-class-name" style={{ color: currentStage.color }}>
            {grade}
          </span>
        </div>

        <div className="confidence-readout">
          <span className="confidence-label">Confidence:</span>
          <span className="confidence-val">{confidencePercent}%</span>
        </div>
      </div>

      {/* Severity Progression Display */}
      <div style={{ marginTop: '1.25rem' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.75rem', color: 'var(--text-muted)', marginBottom: '0.5rem' }}>
          <span>DR Severity Spectrum</span>
          <span>Predicted Stage: {grade}</span>
        </div>
        <div className="severity-stepper">
          {DR_STAGES.map((stage) => {
            const isTarget = stage.id === predicted_class;
            return (
              <div key={stage.id} className={`step-item ${isTarget ? 'active' : ''}`} style={{ color: stage.color }}>
                <div
                  className="step-indicator"
                  style={{
                    backgroundColor: isTarget ? stage.color : 'rgba(255, 255, 255, 0.08)',
                  }}
                />
                <span className="step-label">{stage.label}</span>
              </div>
            );
          })}
        </div>
      </div>

      {/* Screening referral decision */}
      {screening && (
        <div className={`referral-box ${screening.refer ? 'refer' : 'no-refer'}`}>
          {screening.refer ? <AlertTriangle size={20} /> : <CheckCircle2 size={20} />}
          <div>
            <strong className="referral-title">
              {screening.refer ? 'Referral recommended' : 'No referral needed — routine re-screening'}
            </strong>
            <span className="referral-sub">
              Screening grade: {screening.screening_grade_name} (expected grade {Number(screening.expected_grade).toFixed(2)}).
              Referable = Moderate DR or worse.
            </span>
          </div>
        </div>
      )}
    </div>
  );
}
