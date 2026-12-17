import numpy as np
import librosa as lb
import loss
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



def batch_generator(subset, batch_size):
    """
    INP:
        subset: "train", "test" or "validation"
        batch_size: number of chunks in each batch
    OUT:
        yields (X, y) where
            X = mix magnitude spectrograms with shape (batch_size, 1, 512, 128)
            y = drums magnitude spectrograms with shape (batch_size, 1, 512, 128)
    """
    X_batch = []
    y_batch = []

    for mix_chunk, drums_chunk in load_dataset.chunk_generator(subset, chunk_size):
        X_batch.append(STFT(mix_chunk)[0][0])
        y_batch.append(STFT(drums_chunk)[0][0])

        if len(X_batch) == batch_size:
            X_batch = np.array(X_batch)[:, np.newaxis]
            y_batch = np.array(y_batch)[:, np.newaxis]
            yield X_batch, y_batch

            X_batch = []
            y_batch = []






def train(subset, batch_size, n_epochs, learning_rate):
    """
    INP:
        subset: "train", "test" or "validation"
        batch_size: number of chunks in each batch
        n_epochs: number of training epochs
        learning_rate: learning rate 
    """
    unet = model.unet_small()
    model.load_weights(unet, "weights_epoch1_batch20.npz")

    for epoch in range(n_epochs):
        batch_count = 0
        for X_batch, y_batch in batch_generator(subset, batch_size):
            batch_count += 1
            mask = unet.forward(X_batch)
            y_pred = mask * X_batch

            batch_loss = loss.mse(y_batch, y_pred)
            d_out = loss.mse_gradients(y_batch, y_pred)

            print(f"Batch Loss: {batch_loss}")

            d_out = d_out * X_batch

            unet.backward(d_out)

            
            loss.gradient_descent(unet.get_param_layers(), learning_rate)

            print(f"epoch {epoch+1} batch number: {batch_count} processed")

            if batch_count % 10 == 0:
                model.save_weights(unet, f"weights_epoch{epoch+1}_batch{batch_count}.npz")

            
        print(f"Epoch {epoch+1}/{n_epochs}, Loss: {batch_loss}")



train("train", batch_size=2, n_epochs=10, learning_rate=0.001)
