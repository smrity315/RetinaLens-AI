import React, { useState } from 'react';
import { Eye, Layers, SplitSquareVertical } from 'lucide-react';

export default function GradCamViewer({ originalUrl, gradcamUrl, predictedGrade }) {
  const [viewMode, setViewMode] = useState('side-by-side'); // 'side-by-side' | 'overlay' | 'original'

  if (!originalUrl && !gradcamUrl) return null;

  return (
    <div className="glass-card">
      <div className="card-header-bar">
        <div className="card-title-group">
          <Eye className="card-icon" size={20} />
          <h3 className="card-title">Model Interpretability</h3>
        </div>

        <div className="gradcam-view-toggles">
          <button
            className={`toggle-btn ${viewMode === 'side-by-side' ? 'active' : ''}`}
            onClick={() => setViewMode('side-by-side')}
          >
            Side-by-Side
          </button>
          <button
            className={`toggle-btn ${viewMode === 'overlay' ? 'active' : ''}`}
            onClick={() => setViewMode('overlay')}
          >
            Grad-CAM++ Overlay
          </button>
          <button
            className={`toggle-btn ${viewMode === 'original' ? 'active' : ''}`}
            onClick={() => setViewMode('original')}
          >
            Original
          </button>
        </div>
      </div>

      <div className={`gradcam-visual-grid ${viewMode === 'side-by-side' ? 'side-by-side' : ''}`}>
        {(viewMode === 'side-by-side' || viewMode === 'original') && (
          <div className="image-panel">
            <div className="image-panel-label">
              <span>Original Fundus Image</span>
              <span>300 × 300</span>
            </div>
            <div className="image-panel-media">
              <img src={originalUrl} alt="Original Retinal Fundus" />
            </div>
          </div>
        )}

        {(viewMode === 'side-by-side' || viewMode === 'overlay') && (
          <div className="image-panel">
            <div className="image-panel-label">
              <span>Grad-CAM++ Overlay (fundus-cropped)</span>
              <span style={{ color: 'var(--cyan-primary)' }}>{predictedGrade || 'Prediction'}</span>
            </div>
            <div className="image-panel-media">
              {gradcamUrl ? (
                <img src={gradcamUrl} alt="Grad-CAM++ Heatmap Overlay" />
              ) : (
                <div style={{ color: 'var(--text-muted)', fontSize: '0.85rem', padding: '1rem', textAlign: 'center' }}>
                  Visualization unavailable
                </div>
              )}
            </div>
          </div>
        )}
      </div>

      <div className="gradcam-notes">
        <p className="gradcam-primary-desc">
          Grad-CAM++ highlights image regions that contributed most strongly to the model's prediction. Warmer colours mean stronger influence.
        </p>
        <p className="gradcam-sub-note">
          Grad-CAM++ provides qualitative interpretability on a 10 × 10 feature grid and does not constitute lesion-level detection or clinical validation.
        </p>
      </div>
    </div>
  );
}
