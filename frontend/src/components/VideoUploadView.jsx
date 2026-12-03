import React, { useEffect, useState, useRef } from 'react';
import {
  Upload,
  Play,
  RefreshCw,
  AlertTriangle,
  Info,
  Eye,
  BookOpen,
} from 'lucide-react';

import PoseAnalysisResults, { AnalysisProgress, CameraViewControls } from './PoseAnalysisResults';
import { uploadAnalysis } from '../utils/analysis';

const API_BASE = '';
const FILTER_LABELS = {
  auto: 'Auto enhance',
  unblur: 'Unblur / sharpen',
  contrast: 'Contrast',
  low_light: 'Low-light boost',
  denoise: 'Denoise',
};

export default function VideoUploadView({ token, onSaved, active = true }) {
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [analyzing, setAnalyzing] = useState(false);
  const [poseResult, setPoseResult] = useState(null);
  const [error, setError] = useState(null);
  const [videoError, setVideoError] = useState(null);
  const [enhancementFilters, setEnhancementFilters] = useState([]);
  const [enhancementStrengths, setEnhancementStrengths] = useState({});
  const [previewingFilter, setPreviewingFilter] = useState(false);
  const [filterPreviewData, setFilterPreviewData] = useState(null);
  const [showPreviewModal, setShowPreviewModal] = useState(false);
  const [originalFrameB64, setOriginalFrameB64] = useState(null);
  const [progress, setProgress] = useState(null);
  const [view, setView] = useState('unknown');
  const [direction, setDirection] = useState('unknown');
  const videoPlayerRef = useRef(null);
  const overlayRef = useRef(null);
  useEffect(() => {
    if (!active) {
      videoPlayerRef.current?.pause();
      overlayRef.current?.pause();
    }
  }, [active]);
  useEffect(() => {
    if (!analyzing) return;
    const warnBeforeLeaving = (event) => { event.preventDefault(); event.returnValue = ''; };
    window.addEventListener('beforeunload', warnBeforeLeaving);
    return () => window.removeEventListener('beforeunload', warnBeforeLeaving);
  }, [analyzing]);
  useEffect(() => () => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
  }, [previewUrl]);

  const handlePreviewEnhancement = async () => {
    if (!videoPlayerRef.current) return;
    setPreviewingFilter(true);
    setFilterPreviewData(null);
    try {
      const video = videoPlayerRef.current;
      const canvas = document.createElement('canvas');
      canvas.width = video.videoWidth || 640;
      canvas.height = video.videoHeight || 360;
      const ctx = canvas.getContext('2d');
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      const frameDataUrl = canvas.toDataURL('image/jpeg', 0.85);
      setOriginalFrameB64(frameDataUrl);

      const targetFilters = enhancementFilters.length ? enhancementFilters : ['unblur'];
      const res = await fetch(`${API_BASE}/api/pose-enhance-preview`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          image_base64: frameDataUrl,
          filter_type: targetFilters,
          strengths: Object.fromEntries(
            targetFilters.map((filter) => [filter, enhancementStrengths[filter] ?? 1.0]),
          ),
        }),
      });

      if (!res.ok) {
        throw new Error('Failed to generate preview from server');
      }

      const data = await res.json();
      setFilterPreviewData(data);
      setShowPreviewModal(true);
    } catch (err) {
      setError(`Enhancement preview failed: ${err.message}`);
    } finally {
      setPreviewingFilter(false);
    }
  };

  const selectFile = (file) => {
    if (analyzing) return;
    if (file && (!/\.(mp4|mov|webm|avi|mkv|m4v)$/i.test(file.name) || file.size === 0 || file.size > 150 * 1024 ** 2)) {
      setError('Choose a non-empty MP4, MOV, WEBM, AVI, MKV or M4V video up to 150 MB.');
      return;
    }
    if (file) {
      setSelectedFile(file);
      setPreviewUrl(URL.createObjectURL(file));
      setView('unknown');
      setDirection('unknown');
      setPoseResult(null);
      setError(null);
      setVideoError(null);
      setProgress(null);
      setFilterPreviewData(null);
      setShowPreviewModal(false);
    }
  };

  const handleFileChange = (e) => {
    selectFile(e.target.files?.[0]);
    e.target.value = '';
  };

  const handleDrop = (e) => {
    e.preventDefault();
    selectFile(e.dataTransfer.files?.[0]);
  };

  const clearVideo = () => {
    setSelectedFile(null);
    setPreviewUrl(null);
    setPoseResult(null);
    setError(null);
    setVideoError(null);
  };

  const handleAnalyze = async () => {
    if (!selectedFile) return;
    setAnalyzing(true);
    setPoseResult(null);
    setError(null);
    setVideoError(null);

    const form = new FormData();
    form.append('file', selectedFile);
    form.append('camera_view', view);
    form.append('facing_direction', direction);
    form.append('enhancement_filter', enhancementFilters.join(','));
    form.append('enhancement_strengths', JSON.stringify(enhancementStrengths));
    try {
      setPoseResult(await uploadAnalysis(form, token, setProgress));
      onSaved?.();
    } catch (err) {
      setError(err.message || 'Could not analyze this video.');
    } finally {
      setAnalyzing(false);
    }
  };

  const poseVideoUrl = poseResult?.video_url;
  const syncOverlay = (action) => {
    const source = videoPlayerRef.current;
    const overlay = overlayRef.current;
    const metadata = poseResult?.video_metadata;
    if (!source || !overlay || !metadata || !Number.isFinite(overlay.duration)
      || metadata.irregular_frame_intervals || metadata.timestamp_fallback_frames > 0) return;
    if (Math.abs(overlay.currentTime - source.currentTime) > (action === 'seek' ? 0.02 : 0.15)) {
      overlay.currentTime = Math.min(overlay.duration, source.currentTime);
    }
    if (action === 'play') overlay.play().catch(() => {});
    if (action === 'pause') overlay.pause();
  };

  return (
    <div className="view-container upload-view">
      {/* Educational & Disclaimer Banner */}
      <div className="view-disclaimer">
        <Info size={16} color="var(--accent-amber)" style={{ flexShrink: 0, marginTop: '2px' }} />
        <p style={{ fontSize: '0.78rem', color: 'var(--text-muted)', lineHeight: 1.5 }}>
          RunForm provides 2D movement/form observations and is not a medical diagnostic or injury-prediction system.
        </p>
      </div>

      <div className="view-heading">
        <div>
          <h1>Running form analysis</h1>
          <p>
            Upload a video of one runner to measure joint angles and review movement over time.
          </p>
        </div>

      </div>

      {!selectedFile && (
        <div className="upload-layout">
          <div className="upload-dropzone" onDragOver={(e) => e.preventDefault()} onDrop={handleDrop}>
            <input
              id="running-video-input"
              className="visually-hidden"
              type="file"
              onChange={handleFileChange}
              accept=".mp4,.mov,.webm,.avi,.mkv,.m4v"
              aria-labelledby="running-video-label"
              aria-describedby="running-video-formats"
            />
            <label className="upload-picker" htmlFor="running-video-input">
              <span className="upload-icon"><Upload size={25} aria-hidden="true" /></span>
              <strong id="running-video-label">Upload a running video</strong>
              <span className="upload-drop-hint">Drop a video here or choose a file.</span>
              <span className="btn-primary">Choose video</span>
              <span className="upload-formats" id="running-video-formats">MP4, MOV, WEBM, AVI, MKV or M4V up to 150 MB</span>
            </label>
          </div>
          <aside className="glass-panel capture-tips">
            <BookOpen size={22} aria-hidden="true" />
            <h2>Capture tips</h2>
            <ul>
              <li>Film from the side.</li>
              <li>Keep the runner in frame from head to toe.</li>
              <li>Choose a clip with only one person in frame.</li>
              <li>Use a steady camera and good lighting.</li>
            </ul>
          </aside>
        </div>
      )}

      {!selectedFile && error && <p role="alert" className="analysis-warning">{error}</p>}

      {selectedFile && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: '18px' }}>
          <div
            style={{
              display: 'flex',
              justifyContent: 'space-between',
              alignItems: 'center',
              flexWrap: 'wrap',
              gap: '12px',
            }}
          >
            <div style={{ minWidth: 0 }}>
              <h3 style={{ fontSize: '1rem', fontWeight: 700, overflowWrap: 'anywhere' }}>
                {selectedFile.name}
              </h3>
              <p style={{ color: 'var(--text-muted)', fontSize: '0.82rem', marginTop: '3px' }}>
                {(selectedFile.size / (1024 * 1024)).toFixed(2)} MB · MediaPipe Pose
              </p>
            </div>
            <div style={{ display: 'flex', gap: '10px', flexWrap: 'wrap' }}>
              <button className="nav-tab-btn" onClick={clearVideo} disabled={analyzing}>
                Change
              </button>
              <button className="btn-primary" onClick={handleAnalyze} disabled={analyzing}>
                {analyzing ? (
                  <>
                    <RefreshCw size={18} style={{ animation: 'spin 1s linear infinite' }} />
                    Analyzing form...
                  </>
                ) : (
                  <>
                    <Play size={18} />
                    Analyze Form
                  </>
                )}
              </button>
            </div>
          </div>

          {error && (
            <div
              className="glass-panel"
              style={{
                padding: '14px',
                borderLeft: '3px solid var(--accent-rose)',
                display: 'flex',
                gap: '10px',
                alignItems: 'flex-start',
              }}
            >
              <AlertTriangle color="var(--accent-rose)" size={20} />
              <p style={{ fontSize: '0.86rem', color: 'var(--text-muted)', lineHeight: 1.5 }}>
                {error}
              </p>
            </div>
          )}

          {videoError && (
            <div
              className="glass-panel"
              style={{
                padding: '14px',
                borderLeft: '3px solid var(--accent-rose)',
                display: 'flex',
                gap: '10px',
                alignItems: 'flex-start',
              }}
            >
              <AlertTriangle color="var(--accent-rose)" size={20} />
              <p style={{ fontSize: '0.86rem', color: 'var(--text-muted)', lineHeight: 1.5 }}>
                {videoError}
              </p>
            </div>
          )}

          {/* Video Enhancement & Viewpoint Controls Panel */}
          <AnalysisProgress progress={progress} />
          <CameraViewControls view={view} setView={setView} direction={direction} setDirection={setDirection} disabled={analyzing} />
            <div className="glass-panel enhancement-panel">
              <div className="enhancement-header">
                <h2>Video processing</h2>
                <button
                  type="button"
                  className="btn-preview-filter"
                  onClick={handlePreviewEnhancement}
                  disabled={previewingFilter || analyzing}
                  title="Test selected enhancement filter on the current video frame"
                >
                  {previewingFilter ? (
                    <>
                      <RefreshCw size={14} style={{ animation: 'spin 1s linear infinite' }} />
                      Loading preview…
                    </>
                  ) : (
                    <>
                      <Eye size={14} />
                      Preview filter
                    </>
                  )}
                </button>
              </div>

              <fieldset className="processing-options" disabled={analyzing}>
                  <legend>Enhancements, select any that apply</legend>
                  <div className="filter-chips-grid filter-grid">
                  <button
                    type="button"
                    className={`enhancement-chip ${enhancementFilters.length === 0 ? 'active' : ''}`}
                    onClick={() => setEnhancementFilters([])}
                    aria-pressed={enhancementFilters.length === 0}
                    title="Use the original video without enhancement"
                  >
                    <span className="chip-title">None</span>
                  </button>
                  <button
                    type="button"
                    className={`enhancement-chip ${enhancementFilters.includes('auto') ? 'active' : ''}`}
                    onClick={() => setEnhancementFilters((filters) => filters.includes('auto') ? filters.filter((filter) => filter !== 'auto') : [...filters.filter((filter) => filter !== 'auto'), 'auto'])}
                    aria-pressed={enhancementFilters.includes('auto')}
                    title="Adjust low exposure or low contrast when detected"
                  >
                    <span className="chip-title">Auto enhance</span>
                  </button>
                  <button
                    type="button"
                    className={`enhancement-chip ${enhancementFilters.includes('unblur') ? 'active' : ''}`}
                    onClick={() => setEnhancementFilters((filters) => filters.includes('unblur') ? filters.filter((filter) => filter !== 'unblur') : [...filters.filter((filter) => filter !== 'auto'), 'unblur'])}
                    aria-pressed={enhancementFilters.includes('unblur')}
                    title="Sharpen soft edges"
                  >
                    <span className="chip-title">Sharpen</span>
                  </button>
                  <button
                    type="button"
                    className={`enhancement-chip ${enhancementFilters.includes('contrast') ? 'active' : ''}`}
                    onClick={() => setEnhancementFilters((filters) => filters.includes('contrast') ? filters.filter((filter) => filter !== 'contrast') : [...filters.filter((filter) => filter !== 'auto'), 'contrast'])}
                    aria-pressed={enhancementFilters.includes('contrast')}
                    title="Use adaptive contrast to balance shadows and highlights"
                  >
                    <span className="chip-title">Contrast</span>
                  </button>
                  <button
                    type="button"
                    className={`enhancement-chip ${enhancementFilters.includes('low_light') ? 'active' : ''}`}
                    onClick={() => setEnhancementFilters((filters) => filters.includes('low_light') ? filters.filter((filter) => filter !== 'low_light') : [...filters.filter((filter) => filter !== 'auto'), 'low_light'])}
                    aria-pressed={enhancementFilters.includes('low_light')}
                    title="Brighten dark footage"
                  >
                    <span className="chip-title">Low-light boost</span>
                  </button>
                  <button
                    type="button"
                    className={`enhancement-chip ${enhancementFilters.includes('denoise') ? 'active' : ''}`}
                    onClick={() => setEnhancementFilters((filters) => filters.includes('denoise') ? filters.filter((filter) => filter !== 'denoise') : [...filters.filter((filter) => filter !== 'auto'), 'denoise'])}
                    aria-pressed={enhancementFilters.includes('denoise')}
                    title="Reduce grain and sensor noise"
                  >
                    <span className="chip-title">Denoise</span>
                  </button>
                  </div>
              </fieldset>

              {/* Intensity Slider (only when a filter is chosen) */}
              {enhancementFilters.length > 0 && (
                <div className="filter-intensities">
                  {enhancementFilters.map((filter) => {
                    const inputId = `intensity-${filter}`;
                    const strength = enhancementStrengths[filter] ?? 1.0;
                    return (
                      <div className="filter-intensity" key={filter}>
                        <label htmlFor={inputId}>{FILTER_LABELS[filter]} intensity</label>
                        <input
                          id={inputId}
                          type="range"
                          min="0.5"
                          max="2.0"
                          step="0.1"
                          value={strength}
                          disabled={analyzing}
                          onChange={(event) => setEnhancementStrengths((values) => ({
                            ...values,
                            [filter]: parseFloat(event.target.value),
                          }))}
                        />
                        <output htmlFor={inputId}>{strength.toFixed(1)}x</output>
                      </div>
                    );
                  })}
                </div>
              )}
            </div>
          {/* Interactive Before/After Preview Modal */}
          {showPreviewModal && filterPreviewData && (
            <div className="preview-modal-overlay" onClick={() => setShowPreviewModal(false)}>
              <div className="preview-modal-card" onClick={(e) => e.stopPropagation()}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '14px' }}>
                  <div>
                    <h3 style={{ fontSize: '1.05rem', fontWeight: 700, color: 'var(--text-main)' }}>
                      Enhancement Preview: {(Array.isArray(filterPreviewData.filter_type) ? filterPreviewData.filter_type : [filterPreviewData.filter_type]).join(' + ').toUpperCase()}
                    </h3>
                    <p style={{ fontSize: '0.78rem', color: 'var(--text-muted)', marginTop: '2px' }}>
                      {(filterPreviewData.strengths
                        ? Object.entries(filterPreviewData.strengths).map(([filter, strength]) => `${FILTER_LABELS[filter] || filter}: ${strength.toFixed(1)}x`).join(' · ')
                        : `Intensity: ${filterPreviewData.strength}x`)}
                      {' · '}Sharpness gain: +{filterPreviewData.sharpness_improvement_pct}%
                    </p>
                  </div>
                  <button
                    type="button"
                    className="nav-tab-btn"
                    style={{ padding: '4px 10px', fontSize: '0.8rem' }}
                    onClick={() => setShowPreviewModal(false)}
                  >
                    Close
                  </button>
                </div>

                <div className="grid-2col" style={{ gap: '14px' }}>
                  <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
                    <span style={{ fontSize: '0.78rem', fontWeight: 600, color: 'var(--text-muted)' }}>
                      Original Frame (Sharpness: {filterPreviewData.initial_quality?.blur_score})
                    </span>
                    <div className="preview-frame-box">
                      <img src={originalFrameB64} alt="Original frame" style={{ width: '100%', height: 'auto', borderRadius: '6px' }} />
                    </div>
                  </div>

                  <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
                    <span style={{ fontSize: '0.78rem', fontWeight: 600, color: 'var(--accent-cyan)' }}>
                      Enhanced Frame (Sharpness: {filterPreviewData.enhanced_quality?.blur_score})
                    </span>
                    <div className="preview-frame-box">
                      <img src={filterPreviewData.enhanced_image} alt="Enhanced frame" style={{ width: '100%', height: 'auto', borderRadius: '6px' }} />
                    </div>
                  </div>
                </div>

                <div style={{ marginTop: '14px', display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '10px' }}>
                  <div style={{ display: 'flex', gap: '12px', fontSize: '0.78rem', color: 'var(--text-muted)' }}>
                    <span>Initial brightness: {filterPreviewData.initial_quality?.brightness}</span>
                    <span>Enhanced brightness: {filterPreviewData.enhanced_quality?.brightness}</span>
                  </div>
                  <button
                    type="button"
                    className="btn-primary"
                    style={{ padding: '6px 14px', fontSize: '0.82rem' }}
                    onClick={() => setShowPreviewModal(false)}
                  >
                    Use This Filter
                  </button>
                </div>
              </div>
            </div>
          )}

          <div className="grid-2col">
            <div className="glass-panel analysis-video-panel">
              <h4>Original video</h4>
              <div className="video-wrapper">
                <video ref={videoPlayerRef} src={previewUrl} controls playsInline
                  onError={() => setVideoError('This browser cannot preview the video. You can still try analyzing it, or choose an MP4 video for browser playback.')}
                  onPlay={() => syncOverlay('play')} onPause={() => syncOverlay('pause')}
                  onSeeked={() => syncOverlay('seek')} onTimeUpdate={() => syncOverlay('time')} />
              </div>
            </div>
            <div className="glass-panel analysis-video-panel">
              <h4>Skeleton overlay</h4>
              <div className="video-wrapper">
                {poseVideoUrl ? (
                  <video ref={overlayRef} key={poseVideoUrl} src={poseVideoUrl} controls playsInline
                    onError={() => setVideoError('The annotated video could not be played.')} />
                ) : <div className="analysis-placeholder">The overlay will appear after analysis.</div>}
              </div>
            </div>
          </div>
          <PoseAnalysisResults result={poseResult} token={token} />
        </div>
      )}
    </div>
  );
}
