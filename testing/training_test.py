import numpy as np
import librosa as lb

import load_dataset
import training


def test_spectrogram_chunks_keep_phase_and_nyquist():
    rng = np.random.default_rng(42)
    audio = rng.normal(size=2 * training.CHUNK_SIZE + 100).astype(np.float32)

    magnitudes, phases, nyquist_bins = training.prepare_spectrograms(audio)

    assert len(magnitudes) == len(phases) == len(nyquist_bins) == 2
    for index in range(2):
        assert magnitudes[index].shape == (512, 128)
        assert phases[index].shape == (512, 128)
        assert nyquist_bins[index].shape == (1, 128)

        spectrum = np.concatenate(
            (magnitudes[index] * np.exp(1j * phases[index]), nyquist_bins[index])
        )
        chunk = audio[index * training.CHUNK_SIZE:(index + 1) * training.CHUNK_SIZE]
        expected = lb.stft(
            chunk, n_fft=training.N_FFT, hop_length=training.HOP_LENGTH, center=True
        )
        np.testing.assert_allclose(spectrum, expected, rtol=1e-5, atol=1e-5)
        reconstructed = lb.istft(
            spectrum, hop_length=training.HOP_LENGTH, length=training.CHUNK_SIZE
        )
        np.testing.assert_allclose(reconstructed, chunk, rtol=1e-4, atol=1e-5)


def test_spectrogram_chunks_discard_short_audio():
    assert training.prepare_spectrograms(np.zeros(training.CHUNK_SIZE - 1)) == ([], [], [])


def test_load_set_returns_mono_mix_and_drums(monkeypatch):
    class Source:
        audio = np.array([[2.0, 4.0], [6.0, 8.0]])

    class Track:
        audio = np.array([[1.0, 3.0], [5.0, 7.0]])
        targets = {"drums": Source()}

    monkeypatch.setattr(load_dataset.musdb, "DB", lambda **kwargs: [Track()])
    mixes, drums = load_dataset.load_set("train")

    np.testing.assert_array_equal(mixes[0], [2.0, 6.0])
    np.testing.assert_array_equal(drums[0], [3.0, 7.0])
