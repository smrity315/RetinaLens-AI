import React from 'react';
import { AlertTriangle, FolderGit2 } from 'lucide-react';

export default function MissingModelBanner({ message }) {
  return (
    <div className="model-warning-card">
      <AlertTriangle className="warning-icon" size={24} />
      <div style={{ flex: 1 }}>
        <h4>Model Weights Pending in backend/models/</h4>
        <p>
          The FastAPI server is running, but the trained EfficientNet-B3 model files have not yet been detected in the models directory. 
          To enable 5-class predictions and Grad-CAM++, export the trained model with <code>python export_onnx.py</code> so these files exist:
        </p>
        <div className="model-code-box">
          FUNDUS AI/backend/models/<br />
          ├── dr_classifier_b3.onnx<br />
          └── dr_classifier_b3.json
        </div>
        <p style={{ marginTop: '0.6rem', fontSize: '0.8rem', color: 'var(--text-muted)' }}>
          Once the files are copied into the folder, the backend will automatically load them without needing a server restart.
        </p>
      </div>
    </div>
  );
}
