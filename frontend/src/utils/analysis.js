export const stageLabels = {
  uploading: 'Uploading video',
  validating_video: 'Validating video',
  assessing_frame_quality: 'Assessing frame quality',
  extracting_pose_landmarks: 'Extracting pose landmarks',
  processing_landmarks: 'Processing landmarks',
  calculating_biomechanical_features: 'Calculating biomechanical features',
  analyzing_gait_cycles: 'Analyzing gait cycles',
  generating_observations: 'Generating observations',
  rendering_results: 'Rendering skeleton overlay',
  encoding_overlay: 'Encoding overlay video',
  exporting_measurements: 'Exporting measurements',
  complete: 'Analysis complete',
  failed: 'Analysis failed',
};

export async function uploadAnalysis(form, token, onProgress) {
  const bytes = crypto.getRandomValues(new Uint8Array(16));
  bytes[6] = (bytes[6] & 15) | 64;
  bytes[8] = (bytes[8] & 63) | 128;
  const hex = Array.from(bytes, (byte) => byte.toString(16).padStart(2, '0')).join('');
  const id = [hex.slice(0, 8), hex.slice(8, 12), hex.slice(12, 16), hex.slice(16, 20), hex.slice(20)].join('-');
  form.append('progress_id', id);
  const polling = new AbortController();
  onProgress({ stage: 'uploading' });
  const timer = setInterval(async () => {
    try {
      const response = await fetch(`/api/analysis-progress/${id}`, {
        cache: 'no-store', signal: polling.signal,
      });
      if (response.ok) onProgress(await response.json());
    } catch {
      // The upload response remains the source of any analysis error.
    }
  }, 850);
  try {
    const response = await fetch(token ? '/api/analyze-video' : '/api/pose-analysis', {
      method: 'POST', body: form, headers: token ? { Authorization: `Bearer ${token}` } : {},
    });
    if (!response.ok) {
      const body = await response.json().catch(() => ({}));
      throw new Error(typeof body.detail === 'string' ? body.detail : `Analysis failed (${response.status}).`);
    }
    return await response.json();
  } finally {
    clearInterval(timer);
    polling.abort();
    onProgress(null);
  }
}

export async function downloadArtifact(url, token, filename) {
  const response = await fetch(url, { headers: token ? { Authorization: `Bearer ${token}` } : {} });
  if (!response.ok) throw new Error('Download failed.');
  const objectUrl = URL.createObjectURL(await response.blob());
  const link = document.createElement('a');
  link.href = objectUrl;
  link.download = filename;
  link.click();
  setTimeout(() => URL.revokeObjectURL(objectUrl), 1000);
}
