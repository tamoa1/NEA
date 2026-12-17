import librosa
import museval
import numpy as np


def evaluate_audio_metrics(reference_mp3_path, estimate_mp3_path, sr=44100):
  """
    Evaluates SDR, SIR, and SAR between a reference and an estimated MP3 file.
    Returns a dictionary containing the median values for each metric.
    """
  # 1. Load audio files (mono=False preserves stereo channels)
  # librosa loads as (channels, samples) or (samples,) if mono
  ref, _ = librosa.load(reference_mp3_path, sr=sr, mono=False)
  est, _ = librosa.load(estimate_mp3_path, sr=sr, mono=False)

  # 2. Ensure shapes match (channels, samples) -> transpose to (samples, channels)
  if ref.ndim == 1:
    ref = ref[np.newaxis, :]
  if est.ndim == 1:
    est = est[np.newaxis, :]

  ref = ref.T  # Shape: (samples, channels)
  est = est.T  # Shape: (samples, channels)

  # 3. Trim to the shortest length so both arrays match exactly
  min_len = min(ref.shape[0], est.shape[0])
  ref = ref[:min_len, :]
  est = est[:min_len, :]

  # Make channel counts match. A mono estimate can be duplicated to compare
  # against a stereo reference without changing the duration.
  if ref.shape[1] == 1 and est.shape[1] == 2:
      ref = np.repeat(ref, 2, axis=1)
  elif est.shape[1] == 1 and ref.shape[1] == 2:
      est = np.repeat(est, 2, axis=1)

  # 4. Reshape to (nsrc, nsampl, nchan) as expected by museval.evaluate
  # Since we are evaluating a single track/source pair, nsrc = 1
  ref = ref[np.newaxis, :, :]
  est = est[np.newaxis, :, :]

  # 5. Compute metrics (returns arrays of shape (nsrc, nwin) across 1-second frames)
  sdr, isr, sir, sar = museval.evaluate(ref, est)

  # 6. Return median across frames, ignoring NaNs (e.g., silent frames)
  return {
      "SDR": float(np.nanmedian(sdr)),
      "SIR": float(np.nanmedian(sir)),
      "SAR": float(np.nanmedian(sar)),
  }


# --- Example Usage ---
if __name__ == "__main__":
  metrics = evaluate_audio_metrics("C:\\Users\\toma\\Downloads\\All Things Must Pass\\Art of Dying - 2014 Remaster.mp3", "C:\\Users\\toma\\OneDrive\\Desktop\\idek\\all things must pass isolated.mp3")
  print(f"SDR: {metrics['SDR']:.2f} dB")
  print(f"SIR: {metrics['SIR']:.2f} dB")
  print(f"SAR: {metrics['SAR']:.2f} dB")


