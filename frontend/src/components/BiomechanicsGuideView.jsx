import React from 'react';
import { ShieldCheck, Layers, Activity } from 'lucide-react';

export default function BiomechanicsGuideView() {
  return (
    <div className="view-container guide-view">
      <div className="view-heading">
        <div>
          <h1>Biomechanics guide</h1>
          <p>
            RunForm uses video pose points to measure projected joint angles and trunk lean. Suitable side views can also support estimated gait timing.
          </p>
        </div>
      </div>

      <div className="grid-2col">
        <div className="glass-panel" style={{ padding: '18px' }}>
          <h3 style={{ fontSize: '1rem', fontWeight: 700, marginBottom: '12px', display: 'flex', alignItems: 'center', gap: '8px' }}>
            <Activity size={18} color="var(--accent-cyan)" /> Gait timing
          </h3>
          <p style={{ color: 'var(--text-muted)', fontSize: '0.86rem', lineHeight: 1.6, marginBottom: '12px' }}>
            In a suitable side view, foot trajectories can support estimates of initial contact and toe-off.
          </p>
          <ul style={{ display: 'flex', flexDirection: 'column', gap: '8px', fontSize: '0.86rem', lineHeight: 1.5, paddingLeft: '18px' }}>
            <li><strong>Stance</strong> runs from estimated contact to estimated toe-off.</li>
            <li><strong>Swing</strong> runs from toe-off to the same foot’s next contact.</li>
            <li><strong>Cadence</strong> uses the interval between successive alternating contacts.</li>
          </ul>
        </div>

        <div className="glass-panel" style={{ padding: '18px' }}>
          <h3 style={{ fontSize: '1rem', fontWeight: 700, marginBottom: '12px', display: 'flex', alignItems: 'center', gap: '8px' }}>
            <ShieldCheck size={18} color="var(--accent-emerald)" /> Knee angle
          </h3>
          <p style={{ color: 'var(--text-muted)', fontSize: '0.86rem', lineHeight: 1.6, marginBottom: '12px' }}>
            Knee flexion is 180° minus the projected hip–knee–ankle internal angle.
          </p>
          <ul style={{ display: 'flex', flexDirection: 'column', gap: '8px', fontSize: '0.86rem', lineHeight: 1.5, paddingLeft: '18px' }}>
            <li>Use a side view for flexion and a front or rear view for projected knee alignment.</li>
            <li>Phase comparisons align each leg’s cycle by that foot’s estimated initial contact.</li>
          </ul>
        </div>
      </div>

      <div className="glass-panel" style={{ padding: '18px' }}>
        <h3 style={{ fontSize: '1rem', fontWeight: 700, marginBottom: '14px', display: 'flex', alignItems: 'center', gap: '8px' }}>
          <Layers size={18} color="var(--accent-cyan)" /> References
        </h3>
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: '10px' }}>
          <div style={{ padding: '12px', background: 'var(--bg-subtle)', borderRadius: '8px' }}>
            <a href="https://developers.google.com/edge/api/mediapipe/python/mp/tasks/vision/PoseLandmarker">MediaPipe Pose Landmarker</a>
            <p style={{ fontSize: '0.76rem', color: 'var(--text-muted)', marginTop: '5px', lineHeight: 1.45 }}>
              Pose landmarks and timestamped video inference.
            </p>
          </div>
          <div style={{ padding: '12px', background: 'var(--bg-subtle)', borderRadius: '8px' }}>
            <a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC3266867/">Running gait event comparison</a>
            <p style={{ fontSize: '0.76rem', color: 'var(--text-muted)', marginTop: '5px', lineHeight: 1.45 }}>
              Research on contact and toe-off estimation during treadmill and overground running.
            </p>
          </div>
          <div style={{ padding: '12px', background: 'var(--bg-subtle)', borderRadius: '8px' }}>
            <a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC8351929/">FootNet validation study</a>
            <p style={{ fontSize: '0.76rem', color: 'var(--text-muted)', marginTop: '5px', lineHeight: 1.45 }}>
              Validation of kinematic gait timing against synchronized force data.
            </p>
          </div>
        </div>
      </div>
    </div>
  );
}
