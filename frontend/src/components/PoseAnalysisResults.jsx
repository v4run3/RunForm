import React, { useState } from 'react';
import { Activity, AlertTriangle, Download } from 'lucide-react';
import { downloadArtifact, stageLabels } from '../utils/analysis';

const format = (value, digits = 1) => value == null ? 'Not available' : value.toFixed(digits);
const pct = (value) => value == null ? 'Not available' : `${format(value * 100, 0)}%`;
const time = (stat) => stat?.mean == null ? 'Not available' : `${format(stat.mean, 3)} s`;
const colors = ['var(--accent-cyan)', 'var(--accent-amber)'];
const statusLabels = {
  insufficient_data: 'Insufficient usable pose data',
  measurements_only: 'Movement measurements available',
  estimated_running_gait: 'Running gait estimated',
};

export function AnalysisProgress({ progress }) {
  if (!progress) return null;
  return (
    <p role="status" className="analysis-progress">
      {stageLabels[progress.stage]}
      {progress.processed_frames != null && (
        <> · {progress.processed_frames} frames
          {progress.reported_frames != null && <> of {progress.reported_frames} reported</>}
        </>
      )}
    </p>
  );
}

export function CameraViewControls({ view, setView, direction, setDirection, disabled = false }) {
  return (
    <div className="analysis-controls">
      <label>
        Camera view
        <select disabled={disabled} value={view} onChange={(event) => setView(event.target.value)}>
          <option value="unknown">Automatic</option>
          <option value="side">Side</option>
          <option value="front">Front</option>
          <option value="rear">Rear</option>
          <option value="oblique">Oblique</option>
        </select>
      </label>
      <label>
        Side-view facing direction
        <select disabled={disabled} value={direction} onChange={(event) => setDirection(event.target.value)}>
          <option value="unknown">Automatic</option>
          <option value="left">Left</option>
          <option value="right">Right</option>
        </select>
      </label>
    </div>
  );
}

function SignalChart({ title, series, xmax, unit = '°', xUnit = 's', markers = [] }) {
  const visible = series.filter(({ points }) => points?.some(([, value]) => value != null));
  if (!visible.length) return null;
  const values = visible.flatMap(({ points }) => points.flatMap(([, value]) => value == null ? [] : [value]));
  const min = Math.floor(Math.min(...values));
  const max = Math.max(min + 1, Math.ceil(Math.max(...values)));
  const xEnd = xmax || 1;
  const x = (value) => 56 + (value / xEnd) * 506;
  const y = (value) => 144 - ((value - min) / (max - min)) * 122;
  return (
    <figure className="glass-panel signal-chart">
      <figcaption>{title} ({unit})</figcaption>
      <div className="chart-legend">
        {visible.map(({ label, color }) => <span key={label} style={{ color }}>{label}</span>)}
        {markers.length > 0 && <span>Dashed · estimated contact. Dotted · estimated toe-off.</span>}
      </div>
      <svg viewBox="0 0 600 180" role="img" aria-label={`${title} by ${xUnit === '%' ? 'gait cycle phase' : 'time'}`}>
        {[0, 0.5, 1].map((fraction) => {
          const ordinate = min + fraction * (max - min);
          return (
            <g key={fraction}>
              <line x1="56" x2="562" y1={y(ordinate)} y2={y(ordinate)} stroke="var(--border-color, #3e4a5d)" />
              <text x="49" y={y(ordinate) + 4} textAnchor="end">{format(ordinate)}</text>
              <text x={x(fraction * xEnd)} y="166" textAnchor="middle">{format(fraction * xEnd)} {xUnit}</text>
            </g>
          );
        })}
        {markers.map(({ frame, side, timestamp, type }) => (
          <line key={`${side}-${frame}-${type}`} x1={x(timestamp)} x2={x(timestamp)} y1="22" y2="144"
            stroke={side === 'left' ? colors[0] : colors[1]} strokeOpacity="0.45"
            strokeDasharray={type === 'initial_contact' ? '5 4' : '1 4'} />
        ))}
        {visible.map(({ label, points, color }) => {
          let previous = false;
          const path = points.map(([t, value]) => {
            if (value == null) {
              previous = false;
              return '';
            }
            const segment = `${previous ? 'L' : 'M'}${x(t).toFixed(2)},${y(value).toFixed(2)}`;
            previous = true;
            return segment;
          }).join(' ');
          return <path key={label} d={path} fill="none" stroke={color} strokeWidth="2" />;
        })}
      </svg>
    </figure>
  );
}

function MultiplePeopleNotice({ quality, framesAnalyzed }) {
  const count = quality.multiple_person_frames;
  const blocked = quality.multiple_people_blocked_measurements;
  if (!count) return null;
  return (
    <section className="glass-panel runner-notice" aria-label="Multiple people detected">
      <AlertTriangle size={20} aria-hidden="true" />
      <div>
        <h2>Multiple people detected</h2>
        <p>Two or more people were detected in {count.toLocaleString()} of {framesAnalyzed.toLocaleString()} analyzed frames.</p>
        <p>{blocked
          ? 'RunForm withheld joint angles and gait estimates because it could not reliably follow one runner.'
          : 'RunForm excluded the affected frames from measurements.'}</p>
        <p>Trim the video to a section with only one person, crop out bystanders while keeping the runner’s whole body in view, or record a new clip.</p>
      </div>
    </section>
  );
}

function PostureReview({ review }) {
  if (!review || (!review.recommendations.length && !review.capture_guidance)) return null;
  return (
    <section className="glass-panel analysis-report">
      <h2>Posture review</h2>
      {review.recommendations.map(({ metric, title, evidence, example_time_sec, suggestion }) => (
        <div key={metric}>
          <h3>{title}</h3>
          <p>{evidence}{example_time_sec != null && ` Example at ${format(example_time_sec, 2)} s.`}</p>
          <p>{suggestion}</p>
        </div>
      ))}
      {review.capture_guidance && <p>{review.capture_guidance}</p>}
    </section>
  );
}

function MovementComparison({ comparison }) {
  if (!comparison) return null;
  if (comparison.prediction_status !== 'available') return (
    <div className="movement-unavailable">
      <h3>Movement comparison unavailable</h3>
      <p>{comparison.unavailable_reason}</p>
      <p>The reference uses right-facing treadmill profiles with a clear view of the right leg and torso.</p>
    </div>
  );
  const quality = comparison.reliability_information;
  const shap = comparison.shap_baseline != null;
  const signed = (value, digits) => value == null ? '—' : (value > 0 ? '+' : '') + format(value, digits);
  const labels = {
    right_knee_angle: 'Right knee angle',
    right_hip_angle: 'Right trunk–thigh angle',
    forward_lean: 'Forward trunk lean',
  };
  return (
    <section aria-label="Experimental movement comparison" className="movement-comparison">
      <h3>{comparison.model_name} · Experimental movement comparison</h3>
      <dl className="analysis-summary">
        <div><dt>Raw deviation score</dt><dd>{format(comparison.deviation_score, 4)}</dd></div>
        <div><dt>Training median</dt><dd>{format(comparison.reference_median, 3)}</dd></div>
        <div><dt>Reference recordings</dt><dd>{comparison.reference_count}</dd></div>
        <div><dt>Valid pose coverage</dt><dd>{pct(quality.valid_pose_coverage)}</dd></div>
      </dl>
      {comparison.reference_percentile != null && <p>Training reference percentile {format(comparison.reference_percentile)}.
        This is the share of the {comparison.reference_count} training clips scoring at or below this recording, expressed on a 0–100 scale.</p>}
      <p>Higher scores indicate movements less typical of the treadmill recordings used for training.
        The median is a comparison point. There is no pass threshold or probability estimate.</p>
      <p className="analysis-warning">{quality.limitations}</p>
      <details open>
        <summary>Measurements behind the score</summary>
        {shap ? <p>SHAP contributions add to the training mean score of {format(comparison.shap_baseline, 4)}.
          Positive values raise the score and negative values lower it. They describe the model, without establishing a cause.</p>
          : <p>A positive score difference means replacing that input with its training mean lowered the score.</p>}
        <div className="analysis-table">
          <table>
            <thead><tr><th>Input</th><th>Measured</th><th>Training mean</th><th>Difference</th><th>Coverage</th><th>{shap ? 'SHAP contribution' : 'Score difference'}</th></tr></thead>
            <tbody>{comparison.supporting_features.map((feature) => {
              const [metric, stat] = feature.name.split('.');
              return <tr key={feature.name}>
                <th scope="row" title={feature.definition}>{labels[metric] ?? metric} · {stat === 'std' ? 'SD' : 'mean'}</th>
                <td data-label="Measured">{format(feature.value)}°</td>
                <td data-label="Training mean">{format(feature.reference_mean)}°</td>
                <td data-label="Difference">{signed(feature.reference_difference ?? feature.value - feature.reference_mean, 1)}°</td>
                <td data-label="Coverage">{pct(quality.metric_coverage[metric])}</td>
                <td data-label={shap ? 'SHAP contribution' : 'Score difference'}>{signed(shap ? feature.shap_contribution : feature.score_difference, 4)}</td>
              </tr>;
            })}</tbody>
          </table>
        </div>
        <p>{comparison.model_version} · {comparison.feature_schema_version} · Dataset DOI {comparison.dataset_version}</p>
      </details>
    </section>
  );
}

function MachineLearningAssessment({ assessment }) {
  const quality = assessment?.measurement_quality;
  const heading = 'Machine Learning Running-Form Assessment';
  if (!assessment) return <section className="glass-panel analysis-report">
    <h2>{heading}</h2><p>This review predates machine learning assessment.</p>
  </section>;
  const renderPrediction = (prediction) => {
    const name = prediction.target.replaceAll('_', ' ');
    if (prediction.status !== 'available') return <li key={prediction.target}>
      {name} · {prediction.unavailable_reason}
    </li>;
    return <li key={prediction.target}>
      <strong>{name} · {prediction.predicted_class}</strong>
      <p>Uncalibrated model score {format(prediction.score, 2)}.
        {prediction.analysis_interval && ` Video interval ${prediction.analysis_interval.map((v) => format(v, 2)).join('–')} s.`}
      </p>
      <p>{prediction.explanation}</p>
      <ul>{prediction.supporting_features.map((feature) => {
        const coverage = quality.metric_coverage[feature.name.split('.')[0]];
        return <li key={feature.name}>
          {feature.name.replaceAll('_', ' ')} · {format(feature.value, 2)} {feature.unit}
          {coverage != null && ` · ${pct(coverage)} measurement coverage`}
        </li>;
      })}</ul>
    </li>;
  };
  const available = assessment.predictions.filter((entry) => entry.status === 'available');
  const unavailable = assessment.predictions.filter((entry) => entry.status !== 'available');
  return <section className="glass-panel analysis-report">
    <h2>{heading}</h2>
    <MovementComparison comparison={assessment.movement_comparison} />
    {assessment.status === 'unavailable' && <p>No supervised posture labels or class probabilities are available for this review.</p>}
    {available.length > 0 && <ul>{available.map(renderPrediction)}</ul>}
    {assessment.warnings.map((warning) => <p key={warning}>{warning}</p>)}
    {unavailable.length > 0 && <details><summary>Unavailable classifications</summary>
      <ul>{unavailable.map(renderPrediction)}</ul>
    </details>}
    {available.length > 0 && <details><summary>Model limitations</summary>
      <ul>{assessment.limitations.map((item) => <li key={item}>{item}</li>)}</ul>
    </details>}
  </section>;
}

const contactMetrics = [
  ['foot_offset_torso', 'Foot offset', ' torso lengths', 2],
  ['trunk_lean_deg', 'Forward lean', '°', 1],
  ['knee_flexion_deg', 'Knee flexion', '°', 1],
  ['elbow_angle_deg', 'Elbow angle', '°', 1],
];

export function StrideReview({ review }) {
  if (!review) return null;
  const { session, feedback, strides, paired_contacts: paired } = review;
  const comparisons = contactMetrics.filter(([key]) => paired[key].left_minus_right);
  return <section className="glass-panel analysis-report stride-review">
    <h2>Side-view stride review</h2>
    <p className="analysis-warning">Experimental · Unvalidated estimates from 2D video. Camera angle and foot visibility affect these findings.</p>
    {!session.accepted_strides ? <>
      <h3>Insufficient evidence</h3>
      <p>{feedback[0]}</p>
      <p>Try a steady side view with one runner and both feet visible throughout.</p>
    </> : <>
      <dl className="analysis-summary">
        <div><dt>Accepted strides</dt><dd>{session.accepted_strides} of {session.candidate_strides}</dd></div>
        <div><dt>Cadence</dt><dd>{format(session.cadence_spm)} steps/min</dd></div>
        {contactMetrics.map(([key, label, unit, digits]) => {
          const m = session.measurements[key];
          return <div key={key}><dt>{label} at contact</dt>
            <dd>{m.count ? format(m.statistics.mean, digits) + unit : 'Unavailable'}</dd>
            <dt>{m.count} measured contacts</dt></div>;
        })}
      </dl>
      <p>Positive offset places the foot midpoint ahead of the pelvis. Values are averages at estimated initial contact.</p>
      {feedback.filter(note => note.includes('appeared ahead')).map(note => <p key={note}>{note}</p>)}
      <h3>Comparable contacts</h3>
      {comparisons.length ? comparisons.map(([key, label, unit, digits]) =>
        <p key={key}>{label} · left minus right {format(paired[key].left_minus_right.mean, digits)}{unit} across {paired[key].pair_count} pairs</p>
      ) : <p>Too few comparable strides for a left–right comparison.</p>}
    </>}
    {!!strides.length && <details><summary>Inspect {strides.length} candidate strides</summary>
      <div className="analysis-table"><table><thead><tr>
        <th>Contact</th><th>Side</th><th>Frames</th><th>Duration</th>
        {contactMetrics.map(([key,label]) => <th key={key}>{label}</th>)}<th>Evidence</th>
      </tr></thead><tbody>{strides.map(s => <tr key={s.side+s.contact_frame}>
        <td>{format(s.contact_sec,2)} s</td><td>{s.side}</td><td>{s.contact_frame}–{s.end_frame}</td>
        <td>{format(s.stride_sec,2)} s</td>
        {contactMetrics.map(([key,,unit,digits]) => <td key={key}>{s.flags.length || s[key]==null ? '—' : format(s[key],digits)+unit}</td>)}
        <td>{s.flags.length ? 'Excluded · '+s.flags.join(', ').replaceAll('_',' ') : 'Accepted'}</td>
      </tr>)}</tbody></table></div>
    </details>}
  </section>;
}

export default function PoseAnalysisResults({ result, token }) {
  const [downloadError, setDownloadError] = useState(null);
  if (!result?.biomechanical_metrics) return null;
  const video = result.video_metadata;
  const processing = result.processing_summary;
  const view = result.camera_view;
  const quality = result.quality_assessment;
  const gait = result.temporal_metrics;
  const phase = result.asymmetry_analysis;
  const ts = result.time_series;
  const wave = result.gait_cycles.normalized_knee_flexion;
  const events = result.gait_events.preview;
  const warnings = result.warnings.map((warning) => <p className="analysis-warning" key={warning}>{warning}</p>);
  const source = (key, label, index = 0) => ({ points: ts[key], label, color: colors[index] });
  const pair = (metric) => [source(`left_${metric}`, 'Left'), source(`right_${metric}`, 'Right', 1)];
  const save = async (artifact, suffix) => {
    setDownloadError(null);
    try {
      await downloadArtifact(result.output_artifacts[artifact], token, `runform-${result.analysis_id}.${suffix}`);
    } catch (error) {
      setDownloadError(error.message);
    }
  };
  return (
    <div className="pose-results">
      <MultiplePeopleNotice quality={quality} framesAnalyzed={processing.frames_analyzed} />
      <StrideReview review={result.stride_review} />
      <PostureReview review={result.posture_review} />
      <section className="glass-panel analysis-report">
        <h2><Activity size={19} /> Recording quality</h2>
        <p>{statusLabels[result.analysis_status]}</p>
        <dl className="analysis-summary">
          <div><dt>Duration</dt><dd>{format(video.duration_sec, 2)} s</dd></div>
          <div><dt>Resolution</dt><dd>{video.width} × {video.height}</dd></div>
          <div><dt>Effective frame rate</dt><dd>{format(video.effective_sampling_hz)} fps</dd></div>
          <div><dt>Frames analyzed</dt><dd>{processing.frames_analyzed}</dd></div>
          <div><dt>Camera view</dt><dd>{view.value}{view.source === 'override' ? ' (selected)' : ''}</dd></div>
          <div><dt>Automatic view agreement</dt><dd>{pct(view.confidence)}</dd></div>
          <div><dt>Facing direction</dt><dd>{result.running_direction.value}</dd></div>
          <div><dt>Pose detection</dt><dd>{pct(quality.pose_detection_coverage)}</dd></div>
          <div><dt>Valid pose coverage</dt><dd>{pct(quality.valid_pose_coverage)}</dd></div>
          {quality.mean_landmark_coverage != null && <div><dt>Landmark coverage</dt><dd>{pct(quality.mean_landmark_coverage)}</dd></div>}
          <div><dt>Low-light frames</dt><dd>{pct(quality.low_light_fraction)}</dd></div>
          <div><dt>Low-sharpness frames</dt><dd>{pct(quality.low_sharpness_fraction)}</dd></div>
          <div><dt>Frames enhanced</dt><dd>{quality.enhanced_frames}</dd></div>
          <div><dt>Analysis time</dt><dd>{format(result.processing_time.total_seconds)} s</dd></div>
        </dl>
        {quality.multiple_person_frames > 0 ? <details><summary>Video warnings</summary>{warnings}</details> : warnings}
        <div className="history-actions">
          <button type="button" onClick={() => save('report', 'json')}><Download size={15} /> Report JSON</button>
          <button type="button" onClick={() => save('measurements', 'zip')}><Download size={15} /> Full measurements</button>
          <button type="button" onClick={() => save('temporal_windows', 'csv')}><Download size={15} /> Window CSV</button>
        </div>
        {downloadError && <p role="alert">{downloadError}</p>}
      </section>

      <section className="glass-panel analysis-report">
        <h2>Biomechanical measurements</h2>
        <div className="analysis-table">
          <table>
            <thead><tr><th>Measurement</th><th>Mean</th><th>Median</th><th>Min–max</th><th>SD</th><th>Range</th><th>Coverage</th></tr></thead>
            <tbody>
              {Object.entries(result.biomechanical_metrics).map(([key, metric]) => {
                const stats = metric.statistics;
                const unit = metric.unit === 'deg' ? '°' : ` ${metric.unit}`;
                return (
                  <tr key={key}>
                    <th scope="row" title={metric.definition}>{metric.name}</th>
                    {stats ? <>
                      <td>{format(stats.mean)}{unit}</td><td>{format(stats.median)}{unit}</td>
                      <td>{format(stats.min)}–{format(stats.max)}{unit}</td>
                      <td>{format(stats.std)}{unit}</td><td>{format(stats.range_of_motion)}{unit}</td>
                      <td>{pct(metric.coverage)} · {metric.valid_sample_count} frames
                        {metric.reliability === 'limited_coverage' && ' (limited)'}</td>
                    </> : <td colSpan="6">Not available · {metric.unavailable_reason}</td>}
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      <section className="glass-panel analysis-report">
        <h2>Estimated gait and phase comparison</h2>
        {gait.status === 'estimated' ? (
          <dl className="analysis-summary">
            <div><dt>Cadence</dt><dd>{format(gait.cadence_spm)} steps/min</dd></div>
            <div><dt>Same-foot cycles</dt><dd>{gait.valid_cycle_count}</dd></div>
            {result.gait_cycles.same_foot_counts && <div><dt>Left / right cycles</dt>
              <dd>{result.gait_cycles.same_foot_counts.left} / {result.gait_cycles.same_foot_counts.right}</dd></div>}
            <div><dt>Step time</dt><dd>{time(gait.step_sec)}</dd></div>
            <div><dt>Stride time</dt><dd>{time(gait.stride_sec)}</dd></div>
            <div><dt>Stance time</dt><dd>{time(gait.stance_sec)} · {pct(gait.stance_fraction?.mean)}</dd></div>
            <div><dt>Swing time</dt><dd>{time(gait.swing_sec)} · {pct(gait.swing_fraction?.mean)}</dd></div>
            <div><dt>Step time ending left / right</dt><dd>{time(gait.step_by_side_sec.left)} / {time(gait.step_by_side_sec.right)}</dd></div>
            <div><dt>Foot ahead of hip at contact</dt><dd>{format(gait.foot_ahead_of_hip_torso_lengths?.mean, 2)} torso lengths</dd></div>
          </dl>
        ) : <p>Not available · {gait.unavailable_reason}</p>}
        {phase.status === 'available' ? (
          <p>Phase-matched knee flexion · {format(phase.waveform_rmse)}° RMS difference ·
            {' '}{format(phase.peak_flexion_difference)}° peak difference (left minus right).</p>
        ) : <p>Phase-matched knee flexion · Not available · {phase.unavailable_reason}</p>}
        <p>Foot-strike pattern · Not available · {gait.foot_strike.unavailable_reason}</p>
        <p>Physical stride length and speed · Not available · {gait.stride_length.unavailable_reason}</p>
      </section>

      <MachineLearningAssessment assessment={result.ml_assessment} />

      <section className="analysis-charts" aria-label="Movement charts">
        <SignalChart title="Knee flexion" series={pair('knee_flexion')} xmax={video.duration_sec} markers={events} />
        <SignalChart title="Trunk–thigh angle" series={pair('hip_angle')} xmax={video.duration_sec} />
        <SignalChart title="Elbow angle" series={pair('elbow_angle')} xmax={video.duration_sec} />
        <SignalChart title="Trunk lean" series={[source('forward_lean', 'Forward'), source('lateral_lean', 'Lateral', 1)]} xmax={video.duration_sec} />
        <SignalChart title="Valid landmarks" series={[{
          label: 'Valid landmarks', color: colors[0], points: ts.landmark_coverage.map(([t, v]) => [t, v * 100]),
        }]} xmax={video.duration_sec} unit="%" />
        <SignalChart title="Cycle-aligned knee flexion" xUnit="%" xmax={100} series={['left', 'right'].map((side, i) => ({
          label: side === 'left' ? 'Left' : 'Right', color: colors[i],
          points: wave[side]?.map((value, index) => [wave.phase_percent[index], value]),
        }))} />
      </section>

      <section className="glass-panel analysis-report">
        <h2>Observations</h2>
        {result.observations_detail.length > 0 ? <ul>
          {result.observations_detail.map((observation) => <li key={observation.metric}>{observation.text}</li>)}
        </ul> : <p>Coverage was insufficient to generate a movement observation.</p>}
        <details><summary>Measurement limitations</summary>
          <ul>{result.limitations.map((limit) => <li key={limit}>{limit}</li>)}</ul>
        </details>
      </section>
    </div>
  );
}
