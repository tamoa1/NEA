import numpy as np
import librosa as lb
import load_dataset
import model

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



chunk_gen = load_dataset.chunk_generator("train", chunk_size)
X_train, y_train = next(chunk_gen)

print(X_train.shape)
print(y_train.shape)

magnitudes, phases, final_bins = STFT(X_train)

print(magnitudes[0].shape)
print(phases[0].shape)
print(final_bins[0].shape)

X = magnitudes[0][np.newaxis, np.newaxis, :, :] #turning shape (h,w) into (1,1,h,w)
unet = model.unet()
output = unet.forward(X)
print(output.shape)

