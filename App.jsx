import React, { useState, useEffect } from 'react';
import Header from './components/Header';
import Hero from './components/Hero';
import MetricsBar from './components/MetricsBar';
import MissingModelBanner from './components/MissingModelBanner';
import UploadCard from './components/UploadCard';
import ResultCard from './components/ResultCard';
import ProbabilityChart from './components/ProbabilityChart';
import GradCamViewer from './components/GradCamViewer';
import DisclaimerBanner from './components/DisclaimerBanner';
import AboutModal from './components/AboutModal';
import { checkBackendHealth, predictFundusImage } from './services/api';
import { Info, Sparkles, AlertCircle, ScanEye } from 'lucide-react';

export default function App() {
  const [backendStatus, setBackendStatus] = useState({
    status: 'offline',
    models_loaded: false,
    service: 'FUNDUS AI',
  });
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [currentFilePreview, setCurrentFilePreview] = useState(null);
  const [result, setResult] = useState(null);
  const [apiError, setApiError] = useState(null);

  const [modalState, setModalState] = useState({
    isOpen: false,
    tab: 'about',
  });

  const pollHealth = async () => {
    const health = await checkBackendHealth();
    setBackendStatus(health);
  };

  useEffect(() => {
    pollHealth();
    const interval = setInterval(pollHealth, 10000); // Check every 10 seconds
    return () => clearInterval(interval);
  }, []);

  const handleAnalyze = async (file) => {
    setIsAnalyzing(true);
    setApiError(null);
    setResult(null);

    // Keep preview for Grad-CAM side-by-side
    const previewUrl = URL.createObjectURL(file);
    setCurrentFilePreview(previewUrl);

    try {
      const data = await predictFundusImage(file);
      setResult(data);
    } catch (err) {
      setApiError(err.message || 'An error occurred during fundus image analysis.');
    } finally {
      setIsAnalyzing(false);
    }
  };

  return (
    <div className="app-container">
      <Header
        backendStatus={backendStatus}
        onOpenAbout={() => setModalState({ isOpen: true, tab: 'about' })}
        onOpenHowItWorks={() => setModalState({ isOpen: true, tab: 'how-it-works' })}
      />

      <main className="main-content">
        <Hero />
        <MetricsBar />

        {/* Warning if model files are not yet in backend/models/ */}
        {!backendStatus.models_loaded && backendStatus.status !== 'offline' && (
          <MissingModelBanner message={backendStatus.message} />
        )}

        <div className="dashboard-grid">
          {/* Left Column: Upload */}
          <div>
            <UploadCard
              onAnalyze={handleAnalyze}
              isAnalyzing={isAnalyzing}
              disabled={false}
            />

            {apiError && (
              <div className="error-banner" style={{ marginTop: '1.25rem' }}>
                <AlertCircle size={20} style={{ flexShrink: 0, marginTop: '2px' }} />
                <div>
                  <strong style={{ display: 'block', marginBottom: '0.2rem' }}>Prediction Failed</strong>
                  <span>{apiError}</span>
                </div>
              </div>
            )}
          </div>

          {/* Right Column: Results & Interpretability */}
          <div className="results-column">
            {result ? (
              <>
                <ResultCard result={result} />
                <ProbabilityChart
                  classProbabilities={result.class_probabilities}
                  predictedClass={result.predicted_class}
                />
                <GradCamViewer
                  originalUrl={currentFilePreview}
                  gradcamUrl={result.gradcam}
                  predictedGrade={result.grade}
                />
              </>
            ) : (
              <div className="glass-card" style={{ textAlign: 'center', padding: '3.5rem 2rem' }}>
                <div
                  style={{
                    width: '64px',
                    height: '64px',
                    margin: '0 auto 1.25rem',
                    borderRadius: '50%',
                    background: 'rgba(0, 210, 255, 0.08)',
                    border: '1px solid rgba(0, 210, 255, 0.2)',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    color: 'var(--cyan-primary)',
                  }}
                >
                  <ScanEye size={32} />
                </div>
                <h3 style={{ fontSize: '1.25rem', fontWeight: 700, marginBottom: '0.5rem', color: '#ffffff' }}>
                  Awaiting Retinal Image Analysis
                </h3>
                <p style={{ color: 'var(--text-secondary)', maxWidth: '440px', margin: '0 auto', fontSize: '0.9rem', lineHeight: 1.6 }}>
                  Upload a high-resolution fundus photograph in JPG or PNG format. 
                  The platform crops and normalises the fundus, runs EfficientNet-B3 inference, gives a screening referral recommendation, and generates Grad-CAM++ interpretability.
                </p>
                <div
                  style={{
                    display: 'inline-flex',
                    alignItems: 'center',
                    gap: '0.5rem',
                    marginTop: '1.5rem',
                    padding: '0.4rem 0.85rem',
                    background: 'rgba(255, 255, 255, 0.04)',
                    borderRadius: 'var(--radius-sm)',
                    fontSize: '0.775rem',
                    color: 'var(--text-muted)',
                  }}
                >
                  <Sparkles size={14} color="#00d2ff" />
                  <span>300×300 RGB • Ben Graham preprocessing • Grad-CAM++</span>
                </div>
              </div>
            )}
          </div>
        </div>

        <DisclaimerBanner />
      </main>

      <footer className="site-footer">
        <p>FUNDUS AI — 5-Class Diabetic Retinopathy Screening Research Platform</p>
        <p style={{ fontSize: '0.75rem', marginTop: '0.25rem', color: 'var(--text-muted)' }}>
          Research & Educational Demonstration • EfficientNet-B3 trained on APTOS 2019 + DDR
        </p>
      </footer>

      <AboutModal
        isOpen={modalState.isOpen}
        initialTab={modalState.tab}
        onClose={() => setModalState({ isOpen: false, tab: 'about' })}
      />
    </div>
  );
}
