import React, { useState, useRef } from 'react';
import { UploadCloud, Image as ImageIcon, X, Loader2, Sparkles, AlertCircle } from 'lucide-react';

const ALLOWED_EXTS = ['jpg', 'jpeg', 'png'];
const MAX_SIZE_MB = 10;

export default function UploadCard({ onAnalyze, isAnalyzing, disabled }) {
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [isDragActive, setIsDragActive] = useState(false);
  const [localError, setLocalError] = useState(null);
  const [loadingStep, setLoadingStep] = useState(0);

  const fileInputRef = useRef(null);

  const validateAndSetFile = (file) => {
    setLocalError(null);
    if (!file) return;

    const ext = file.name.split('.').pop().toLowerCase();
    if (!ALLOWED_EXTS.includes(ext)) {
      setLocalError(`Unsupported format (.${ext}). Only JPG, JPEG, and PNG images are supported.`);
      return;
    }

    if (file.size > MAX_SIZE_MB * 1024 * 1024) {
      setLocalError(`File size exceeds ${MAX_SIZE_MB}MB limit. Please upload a smaller image.`);
      return;
    }

    setSelectedFile(file);
    const objectUrl = URL.createObjectURL(file);
    setPreviewUrl(objectUrl);
  };

  const handleDragOver = (e) => {
    e.preventDefault();
    setIsDragActive(true);
  };

  const handleDragLeave = (e) => {
    e.preventDefault();
    setIsDragActive(false);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setIsDragActive(false);
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      validateAndSetFile(e.dataTransfer.files[0]);
    }
  };

  const handleFileChange = (e) => {
    if (e.target.files && e.target.files.length > 0) {
      validateAndSetFile(e.target.files[0]);
    }
  };

  const handleLoadSample = async () => {
    try {
      setLocalError(null);
      const res = await fetch('/sample_fundus.png');
      const blob = await res.blob();
      const sampleFile = new File([blob], 'sample_fundus.png', { type: 'image/png' });
      validateAndSetFile(sampleFile);
    } catch (e) {
      setLocalError('Failed to load sample fundus photograph.');
    }
  };

  const clearSelection = () => {
    setSelectedFile(null);
    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
      setPreviewUrl(null);
    }
    setLocalError(null);
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
  };

  const handleAnalyzeClick = () => {
    if (!selectedFile || isAnalyzing) return;
    setLoadingStep(0);

    const stepTimer1 = setTimeout(() => setLoadingStep(1), 1200);
    const stepTimer2 = setTimeout(() => setLoadingStep(2), 2400);

    onAnalyze(selectedFile).finally(() => {
      clearTimeout(stepTimer1);
      clearTimeout(stepTimer2);
    });
  };

  const formatFileSize = (bytes) => {
    if (!bytes) return '0 B';
    const k = 1024;
    const sizes = ['B', 'KB', 'MB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return parseFloat((bytes / Math.pow(k, i)).toFixed(1)) + ' ' + sizes[i];
  };

  const loadingMessages = [
    'Analyzing retinal image...',
    'Running EfficientNet-B3 model...',
    'Generating Grad-CAM++ interpretation...',
  ];

  return (
    <div className="glass-card">
      <div className="card-header-bar">
        <div className="card-title-group">
          <UploadCloud className="card-icon" size={20} />
          <h2 className="card-title">Upload Fundus Image</h2>
        </div>
      </div>

      <input
        type="file"
        ref={fileInputRef}
        onChange={handleFileChange}
        accept=".jpg,.jpeg,.png,image/jpeg,image/png"
        style={{ display: 'none' }}
      />

      {!previewUrl ? (
        <div
          className={`dropzone ${isDragActive ? 'drag-active' : ''}`}
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          onDrop={handleDrop}
          onClick={() => fileInputRef.current?.click()}
        >
          <div className="dropzone-icon-wrap">
            <UploadCloud size={30} />
          </div>
          <h3 className="dropzone-title">Upload Fundus Image</h3>
          <p className="dropzone-subtitle">Drag & drop your image here or browse</p>
          <span className="dropzone-formats">Supports JPG, JPEG, PNG (Max 10MB)</span>
        </div>
      ) : (
        <div className="preview-container">
          <div className="preview-media-box">
            <img src={previewUrl} alt="Retinal Preview" className="preview-img" />
          </div>
          <div className="preview-info-bar">
            <span className="preview-filename">{selectedFile?.name}</span>
            <div style={{ display: 'flex', alignItems: 'center', gap: '1rem' }}>
              <span className="preview-filesize">{formatFileSize(selectedFile?.size)}</span>
              {!isAnalyzing && (
                <button className="clear-btn" onClick={clearSelection} title="Remove image">
                  <X size={16} />
                  <span>Remove</span>
                </button>
              )}
            </div>
          </div>
        </div>
      )}

      {localError && (
        <div className="error-banner">
          <AlertCircle size={18} style={{ flexShrink: 0, marginTop: '2px' }} />
          <span>{localError}</span>
        </div>
      )}

      {isAnalyzing && (
        <div className="loading-box">
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', gap: '0.75rem' }}>
            <Loader2 className="spinner" size={20} color="#00d2ff" />
            <span style={{ fontWeight: 600, color: '#f8fafc' }}>
              {loadingMessages[loadingStep]}
            </span>
          </div>
          <div className="loading-steps">
            <span style={{ fontSize: '0.775rem', color: 'var(--text-muted)' }}>
              Step {loadingStep + 1} of 3: Fundus preprocessing, inference & explanation
            </span>
          </div>
        </div>
      )}

      <div className="upload-actions">
        <button
          className="btn-secondary"
          onClick={() => fileInputRef.current?.click()}
          disabled={isAnalyzing}
          id="btn-choose-image"
        >
          <ImageIcon size={18} />
          <span>Choose Image</span>
        </button>

        <button
          className="btn-secondary"
          onClick={handleLoadSample}
          disabled={isAnalyzing}
          id="btn-sample-image"
          title="Load pre-bundled research fundus photograph"
        >
          <Sparkles size={18} color="#00d2ff" />
          <span>Sample Image</span>
        </button>

        <button
          className="btn-primary"
          onClick={handleAnalyzeClick}
          disabled={!selectedFile || isAnalyzing || disabled}
          id="btn-analyze-image"
        >
          {isAnalyzing ? (
            <>
              <Loader2 className="spinner" size={18} />
              <span>Analyzing...</span>
            </>
          ) : (
            <>
              <Sparkles size={18} />
              <span>Analyze Image</span>
            </>
          )}
        </button>
      </div>
    </div>
  );
}
