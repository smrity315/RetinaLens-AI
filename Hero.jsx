import React from 'react';
import { Sparkles, ShieldCheck } from 'lucide-react';

export default function Hero() {
  return (
    <section className="hero-section">
      <div className="hero-badge">
        <Sparkles size={14} />
        <span>Diabetic Retinopathy Screening Research Platform</span>
      </div>
      <h1 className="hero-title">
        AI-Powered Diabetic Retinopathy Analysis
      </h1>
      <p className="hero-subtitle">
        Upload a retinal fundus image to receive an AI-based 5-class diabetic retinopathy prediction with confidence scores, a screening referral recommendation, and Grad-CAM++ visualization.
      </p>
    </section>
  );
}
