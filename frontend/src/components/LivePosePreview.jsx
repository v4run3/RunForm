import React, { useEffect, useState } from 'react';

export default function LivePosePreview({ videoRef, view, direction }) {
  const [sample, setSample] = useState(null);
  const [unavailable, setUnavailable] = useState(false);

  useEffect(() => {
    const url = new URL('/api/pose-preview', window.location.href);
    url.protocol = url.protocol === 'https:' ? 'wss:' : 'ws:';
    url.search = new URLSearchParams({ view, direction });
    const socket = new WebSocket(url);
    const canvas = document.createElement('canvas');
    const context = canvas.getContext('2d');
    let waiting = false;
    let closed = false;
    socket.onmessage = ({ data }) => {
      if (closed) return;
      setSample(JSON.parse(data));
      setUnavailable(false);
      waiting = false;
    };
    socket.onclose = () => {
      if (!closed) setUnavailable(true);
    };
    const timer = setInterval(() => {
      const video = videoRef.current;
      if (waiting || socket.readyState !== WebSocket.OPEN || !video?.videoWidth || video.readyState < 2) return;
      const scale = Math.min(1, 640 / Math.max(video.videoWidth, video.videoHeight));
      canvas.width = Math.round(video.videoWidth * scale);
      canvas.height = Math.round(video.videoHeight * scale);
      context.drawImage(video, 0, 0, canvas.width, canvas.height);
      waiting = true;
      canvas.toBlob((frame) => {
        if (frame && socket.readyState === WebSocket.OPEN) socket.send(frame);
        else waiting = false;
      }, 'image/jpeg', 0.76);
    }, 125);
    return () => {
      closed = true;
      clearInterval(timer);
      socket.close();
    };
  }, [videoRef, view, direction]);

  if (unavailable) return <p className="analysis-progress">Live pose preview unavailable. Recording analysis is still available.</p>;
  if (!sample) return <p className="analysis-progress">Connecting to live pose preview</p>;
  const readings = [
    ['Left knee flexion', sample.metrics.left_knee_flexion],
    ['Right knee flexion', sample.metrics.right_knee_flexion],
    ['Forward trunk lean', sample.metrics.forward_lean],
    ['Lateral trunk lean', sample.metrics.lateral_lean],
  ].filter(([, value]) => value != null);
  return (
    <div className="analysis-progress">
      <p>Live landmark coverage {Math.round(sample.landmark_coverage * 100)}% over the past 2 seconds</p>
      <p className="live-runner-warning" role="status">
        {sample.multiple_people && 'Multiple people detected. Reframe the camera so only the runner is visible.'}
      </p>
      {readings.length > 0 && <p>{readings.map(([name, value]) => `${name} ${value.toFixed(1)}°`).join(' · ')}</p>}
    </div>
  );
}
