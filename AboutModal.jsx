import React from 'react';
import { X, Cpu, Layers, BarChart, ShieldCheck } from 'lucide-react';

export default function AboutModal({ isOpen, onClose, initialTab = 'about' }) {
  if (!isOpen) return null;

  return (
    <div className="modal-overlay" onClick={onClose}>
      <div className="modal-content" onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.6rem' }}>
            <Cpu size={20} color="#00d2ff" />
            <h3 style={{ fontSize: '1.25rem', fontWeight: 700, color: '#ffffff' }}>
              {initialTab === 'how-it-works' ? 'How FUNDUS AI Works' : 'Model Architecture & Specifications'}
            </h3>
          </div>
          <button className="modal-close-btn" onClick={onClose}>
            <X size={20} />
          </button>
        </div>

        <div className="modal-section">
          <h4>1. 5-Class Diabetic Retinopathy Definition</h4>
          <p>
            Diabetic Retinopathy (DR) severity is graded into five distinct clinical stages according to the International Clinical Diabetic Retinopathy scale:
          </p>
          <ul style={{ marginTop: '0.5rem' }}>
            <li><strong>Class 0 (No DR):</strong> No retinal abnormalities detected.</li>
            <li><strong>Class 1 (Mild DR):</strong> Microaneurysms only.</li>
            <li><strong>Class 2 (Moderate DR):</strong> More than microaneurysms but less than severe NPDR.</li>
            <li><strong>Class 3 (Severe DR):</strong> Severe non-proliferative DR (e.g. &gt;20 intraretinal hemorrhages in each of 4 quadrants, venous beading, or IRMA).</li>
            <li><strong>Class 4 (Proliferative DR):</strong> Neovascularization and/or vitreous/preretinal hemorrhage.</li>
          </ul>
        </div>

        <div className="modal-section">
          <h4>2. EfficientNet-B3 Classifier &amp; Preprocessing</h4>
          <p>
            A single ImageNet-pretrained EfficientNet-B3 (PyTorch) fine-tuned at 300 × 300 on APTOS 2019, supplemented with DDR Severe/PDR images. Training used class-balanced cross-entropy and two-stage fine-tuning. The app serves the exported model with ONNX Runtime.
          </p>
          <p style={{ marginTop: '0.5rem', fontFamily: 'var(--font-mono)', fontSize: '0.8rem', background: 'rgba(0,0,0,0.3)', padding: '0.5rem', borderRadius: '4px' }}>
            crop &amp; pad → CLAHE → resize 300 → resize 345 → Ben Graham filter → resize 300 → ImageNet normalise<br />
            Predicted grade = argmax(softmax)<br />
            Referral = expected grade with tuned thresholds ≥ Moderate DR
          </p>
        </div>

        <div className="modal-section">
          <h4>3. APTOS 2019 Test Benchmark (366 images)</h4>
          <p>
            The final model achieved the following on the held-out APTOS 2019 test split:
          </p>
          <ul style={{ marginTop: '0.5rem' }}>
            <li><strong>Accuracy:</strong> 83.06%</li>
            <li><strong>Quadratic Weighted Kappa (QWK):</strong> 0.9116</li>
            <li><strong>Macro F1:</strong> 0.6617 · <strong>Weighted F1:</strong> 0.832</li>
            <li><strong>Referable DR (≥ Moderate):</strong> sensitivity 93.4%, specificity 91.7%</li>
            <li><strong>Validation set:</strong> accuracy 78.96%, QWK 0.8808</li>
          </ul>
          <p style={{ fontSize: '0.775rem', color: 'var(--text-muted)', marginTop: '0.35rem' }}>
            *These metrics represent academic research benchmarks and must not be interpreted as validated clinical performance.
          </p>
        </div>

        <div className="modal-section">
          <h4>4. Grad-CAM++ Qualitative Interpretability</h4>
          <p>
            Visual explanations are produced with Grad-CAM++ on the last convolutional block of EfficientNet-B3 (1536 × 10 × 10 features), upsampled and masked to the fundus.
          </p>
          <p style={{ marginTop: '0.5rem', fontSize: '0.8rem', color: 'var(--text-secondary)' }}>
            Grad-CAM++ highlights image regions that contributed most strongly to the model's prediction. It provides qualitative interpretability and does not constitute lesion-level detection or clinical validation.
          </p>
        </div>

        <div style={{ marginTop: '2rem', display: 'flex', justifyContent: 'flex-end' }}>
          <button className="btn-secondary" onClick={onClose} style={{ padding: '0.5rem 1.25rem' }}>
            Close
          </button>
        </div>
      </div>
    </div>
  );
}
