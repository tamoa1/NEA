import model
import numpy as np
import librosa as lb
import soundfile as sf


nFFT = 1024
hop_length = 256

n_frames = 128              # width of spectrogram
chunk_size = hop_length * (n_frames - 1)


def STFT(audio, n_fft=nFFT, hop_length=hop_length):
    """
    INP:
        audio: 1D numpy array of a chunk of audio samples
        n_fft: FFT window size
        hop_length: hop length for STFT

    OUT:
        magnitudes: list of magnitude spectrograms
        phases: list of phases
        final_bins: list of final frequency bins
    """
    magnitudes = []
    phases = []
    final_bins = []

    out = lb.stft(audio, n_fft=n_fft, hop_length=hop_length, center=True)

    magnitudes.append(np.abs(out[:-1]))
    phases.append(np.angle(out[:-1]))
    final_bins.append(out[-1:].copy())

    return magnitudes, phases, final_bins


def iSTFT(complex_spec, hop_length=hop_length):
    """
    INP:
        complex_spec: complex spectrogram with final frequency bins appended
        hop_length: hop length for iSTFT

    OUT:
        audio: reconstructed audio signal
    """
    # Separate the final frequency bins
    final_bins = complex_spec[:, -1:, :]
    complex_spec = complex_spec[:, :-1, :]

    # Reconstruct the audio signal using inverse STFT
    audio = lb.istft(complex_spec[0], hop_length=hop_length, center=True)
    return audio



def isolate_drums(unet, audio, progress_callback=None):
    """
    INP:
        unet: trained model
        audio_file: audio  as a numpy array
    OUT:
        isolates drums from the audio file
    """

    original_length = len(audio)
    padded_length = ((original_length + chunk_size - 1) // chunk_size) * chunk_size
    audio = np.pad(audio, (0, padded_length - original_length))
    output = []
    chunk_count = len(audio) // chunk_size

    for index, start in enumerate(range(0, len(audio), chunk_size)):
        chunk = audio[start:start + chunk_size]
        magnitudes, phases, final_bins = STFT(chunk)

        magnitude = magnitudes[0]
        phase = phases[0]
        final_bin = final_bins[0]
        model_input = magnitude[np.newaxis, np.newaxis]
        drum_mask = unet.forward(model_input)
        drum_magnitude = drum_mask[0] * magnitude

        complex_spec = drum_magnitude * np.exp(1j * phase[np.newaxis])
        complex_spec = np.concatenate([complex_spec, final_bin[np.newaxis]], axis=1)
        output.append(iSTFT(complex_spec, hop_length=hop_length)[:chunk_size])

        if progress_callback is not None:
            progress_callback(index + 1, chunk_count)

        out = np.concatenate(output)[:original_length]
    return out


def separate_file(input_path, output_path, weights_path, progress_callback=None):
    audio, sample_rate = sf.read(input_path, always_2d=True)
    audio = audio.mean(axis=1)

    unet = model.unet_small()
    model.load_weights(unet, weights_path)
    drums = isolate_drums(unet, audio, progress_callback)
    sf.write(output_path, drums, sample_rate)



