import React, { useEffect, useState } from 'react';
import { Download, FileText, RefreshCw } from 'lucide-react';
import { downloadArtifact } from '../utils/analysis';
import PoseAnalysisResults from './PoseAnalysisResults';

const API_BASE = '';

export default function AnalysisHistoryView({ token, refreshKey }) {
  const [items, setItems] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [manualRefresh, setManualRefresh] = useState(0);
  const [query, setQuery] = useState('');
  const [sort, setSort] = useState('newest');
  const [selected, setSelected] = useState(null);
  const visibleItems = items.filter((item) => item.filename.toLowerCase().includes(query.trim().toLowerCase()))
    .sort((a, b) => sort === 'name' ? a.filename.localeCompare(b.filename)
      : sort === 'oldest' ? a.created_at - b.created_at : b.created_at - a.created_at);

  useEffect(() => {
    let ignore = false;
    const fetchHistory = async () => {
      setLoading(true);
      setError(null);
      try {
        const res = await fetch(`${API_BASE}/api/analyses`, {
          headers: { Authorization: `Bearer ${token}` },
        });
        const data = await res.json().catch(() => []);
        if (!res.ok) {
          throw new Error(data.detail || 'Could not load history');
        }
        if (!ignore) {
          setItems(Array.isArray(data) ? data : []);
        }
      } catch (err) {
        if (!ignore) {
          setError(err.message || 'Could not load history');
        }
      } finally {
        if (!ignore) {
          setLoading(false);
        }
      }
    };

    fetchHistory();
    return () => {
      ignore = true;
    };
  }, [token, refreshKey, manualRefresh]);

  const loadHistory = () => {
    setManualRefresh((prev) => prev + 1);
  };

  const download = async (url, filename) => {
    try {
      await downloadArtifact(url, token, filename);
    } catch (err) {
      setError(err.message);
    }
  };

  return (
    <div className="view-container">
      <div className="view-heading">
        <div>
          <h1>Analysis history</h1>
          <p>
            Saved reviews for this account.
          </p>
        </div>
        <button className="nav-tab-btn" type="button" onClick={loadHistory} disabled={loading}>
          <RefreshCw size={15} /> Refresh
        </button>
      </div>

      {error && <div className="glass-panel" style={{ padding: '14px', color: 'var(--accent-rose)' }}>{error}</div>}
      {loading && <div className="glass-panel" style={{ padding: '18px', color: 'var(--text-muted)' }}>Loading...</div>}
      {!loading && !error && items.length === 0 && (
        <div className="glass-panel history-empty">
          No saved reviews yet. Upload a video and run a review to see it here.
        </div>
      )}

      {items.length > 0 && <div className="history-toolbar">
        <label>Search videos<input type="search" value={query} placeholder="Search by filename"
          onChange={(event) => setQuery(event.target.value)} /></label>
        <label>Sort by<select value={sort} onChange={(event) => setSort(event.target.value)}>
          <option value="newest">Newest first</option><option value="oldest">Oldest first</option>
          <option value="name">Filename</option>
        </select></label>
        <p role="status">{visibleItems.length} of {items.length} reviews</p>
        {query && <button className="nav-tab-btn" onClick={() => setQuery('')}>Clear search</button>}
      </div>}
      {items.length > 0 && visibleItems.length === 0 && <p>No videos match your search.</p>}
      {selected && <SavedReview key={selected.id} item={selected} token={token} onClose={() => setSelected(null)} />}

      <div className="history-list">
        {visibleItems.map((item) => {
          const created = new Date(item.created_at * 1000).toLocaleString();
          return (
            <article className="glass-panel history-item" key={item.id}>
              <div>
                <h3>{item.filename}</h3>
                <p>{created}</p>
                <div className="history-meta">
                  <span>{item.summary.camera_view || 'Archived review'}</span>
                  {item.summary.valid_cycle_count != null && <span>{item.summary.valid_cycle_count} detected cycles</span>}
                </div>
              </div>
              <div className="history-actions">
                <button type="button" onClick={() => setSelected(item)} aria-pressed={selected?.id === item.id}>
                  <FileText size={15} /> Open review
                </button>
                <button type="button" onClick={() => download(item.annotated_video_url, `runform-${item.id}.mp4`)}>
                  <Download size={15} /> Video
                </button>
                <button type="button" onClick={() => download(item.report_download_url, `runform-${item.id}.json`)}>
                  <FileText size={15} /> Report
                </button>
                {item.export_download_url && (
                  <button type="button" onClick={() => download(item.export_download_url, `runform-${item.id}.zip`)}>
                    <Download size={15} /> Measurements
                  </button>
                )}
              </div>
            </article>
          );
        })}
      </div>
    </div>
  );
}

function SavedReview({ item, token, onClose }) {
  const [report, setReport] = useState(null);
  const [videoUrl, setVideoUrl] = useState(null);
  const [error, setError] = useState(null);
  const [videoError, setVideoError] = useState(null);
  useEffect(() => {
    const controller = new AbortController();
    let objectUrl;
    const options = { headers: { Authorization: `Bearer ${token}` }, signal: controller.signal };
    async function loadReport() {
      try {
        const response = await fetch(item.report_download_url, options);
        if (!response.ok) throw new Error('Could not open this report. Close it and try again.');
        const data = await response.json();
        if (!controller.signal.aborted) setReport(data);
      } catch (err) {
        if (!controller.signal.aborted) setError(err.message);
      }
    }
    async function loadVideo() {
      try {
        const response = await fetch(item.annotated_video_url, options);
        if (!response.ok) throw new Error('Overlay unavailable. You can still review the measurements.');
        const blob = await response.blob();
        if (controller.signal.aborted) return;
        objectUrl = URL.createObjectURL(blob);
        setVideoUrl(objectUrl);
      } catch (err) {
        if (!controller.signal.aborted) setVideoError(err.message);
      }
    }
    loadReport();
    loadVideo();
    return () => {
      controller.abort();
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [item, token]);
  return <section className="saved-review" aria-label={`Saved review: ${item.filename}`}>
    <div className="view-heading"><h2>{item.filename}</h2>
      <button className="nav-tab-btn" onClick={onClose}>Close review</button></div>
    {error && <p role="alert">{error}</p>}
    {!report && !error && <p role="status">Loading report...</p>}
    {videoError ? <p role="alert">{videoError}</p> : videoUrl
      ? <video className="saved-review-video" src={videoUrl} controls playsInline
        onError={() => setVideoError('This browser could not play the overlay. Try downloading the video.')} />
      : <p role="status">Loading overlay...</p>}
    {report?.biomechanical_metrics ? <PoseAnalysisResults result={report} token={token} />
      : report && <p>This archived report uses an older format. Use Report to download its measurements.</p>}
  </section>;
}
