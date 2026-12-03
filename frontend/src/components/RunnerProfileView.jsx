import { useEffect, useState } from 'react';

const measurements = [
  { key: 'height_cm', label: 'Height (cm)', min: 30, max: 300 },
  { key: 'weight_kg', label: 'Weight (kg)', min: 2, max: 700 },
];

function inputValues(profile) {
  return {
    height_cm: String(profile.height_cm ?? ''),
    weight_kg: String(profile.weight_kg ?? ''),
  };
}

async function requestProfile(token, options = {}) {
  const response = await fetch('/api/profile', {
    ...options,
    cache: 'no-store',
    headers: { ...options.headers, Authorization: `Bearer ${token}` },
  });
  if (response.status === 401) throw new Error('Your session expired. Sign in again to access your profile.');
  if (!response.ok) {
    throw new Error(options.method === 'PUT' ? 'Could not save your changes. Try again.' : 'Could not load your profile.');
  }
  return response.json();
}

export default function RunnerProfileView({ session: { user, token } }) {
  const [profile, setProfile] = useState(null);
  const [inputs, setInputs] = useState(null);
  const [error, setError] = useState('');
  const [attempt, setAttempt] = useState(0);
  const [saving, setSaving] = useState(false);
  const [saved, setSaved] = useState(false);

  useEffect(() => {
    const controller = new AbortController();
    requestProfile(token, { signal: controller.signal }).then((data) => {
      if (controller.signal.aborted) return;
      setProfile(data);
      setInputs(inputValues(data));
    }).catch((err) => {
      if (!controller.signal.aborted) setError(err.message);
    });
    return () => controller.abort();
  }, [token, attempt]);

  const changed = profile && measurements.some(({ key }) => inputs[key] !== String(profile[key] ?? ''));

  async function save(event) {
    event.preventDefault();
    setError('');
    setSaved(false);
    setSaving(true);
    try {
      const data = await requestProfile(token, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          height_cm: inputs.height_cm === '' ? null : Number(inputs.height_cm),
          weight_kg: inputs.weight_kg === '' ? null : Number(inputs.weight_kg),
        }),
      });
      setProfile(data);
      setInputs(inputValues(data));
      setSaved(true);
    } catch (err) {
      setError(err.message);
    } finally {
      setSaving(false);
    }
  }

  return (
    <div className="view-container">
      <div className="view-heading"><div><h1>Profile</h1><p>{user.name} · {user.email}</p></div></div>
      <section className="glass-panel runner-profile" aria-labelledby="runner-measurements">
        <h2 id="runner-measurements">Body measurements</h2>
        <p>Both fields are optional. Clear a field and save to remove it from your account.</p>
        {error && <p role="alert" className="analysis-warning">{error}</p>}
        {!profile && (error ? (
          <button type="button" className="nav-tab-btn" onClick={() => { setError(''); setAttempt(attempt + 1); }}>
            Try again
          </button>
        ) : <p role="status">Loading profile…</p>)}
        {profile && (
          <form className="auth-form" onSubmit={save}>
            <div className="grid-2col">
              {measurements.map(({ key, label, min, max }) => (
                <label key={key}>
                  {label}
                  <input type="number" inputMode="decimal" min={min} max={max} step="any" disabled={saving}
                    value={inputs[key]} onChange={(event) => {
                      setInputs({ ...inputs, [key]: event.target.value });
                      setSaved(false);
                      setError('');
                    }} />
                </label>
              ))}
            </div>
            <dl className="runner-profile-bmi">
              <dt>Body mass index (BMI)</dt>
              <dd>{profile.bmi == null ? 'Save both measurements to calculate BMI.' : `${profile.bmi.toFixed(1)} kg/m²`}</dd>
              {changed && profile.bmi != null && <dd>BMI updates when you save.</dd>}
            </dl>
            <p>Video analysis measures movement from the clip. Your profile measurements are for reference.</p>
            <div className="runner-profile-actions">
              <button type="submit" className="btn-primary" disabled={!changed || saving}>
                {saving ? 'Saving…' : 'Save measurements'}
              </button>
              {saved && <span role="status">Measurements saved.</span>}
            </div>
          </form>
        )}
      </section>
    </div>
  );
}
