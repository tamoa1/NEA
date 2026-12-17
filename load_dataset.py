import musdb 
import numpy as np



def load_set(subset):
    """
    INP:
    subset = 'train' or 'test' or 'validation' 
    OUT:
    mix = numpy array of the original audio
    drums = numpy array of the drums 
    """

    set = musdb.DB(root='C:/Users/toma/OneDrive/Documents/visual studio code/data/MUSDB18', subsets=subset)
    
    mix = []
    drums = []

    for track in set:
        current_mix = track.audio
        current_drums = track.targets['drums'].audio

        mix_mono = np.mean(current_mix, axis=1)
        drums_mono = np.mean(current_drums, axis=1)

        mix.append(mix_mono) 
        drums.append(drums_mono) 

    
    return mix, drums



def chunk_audio(audio, chunk_size):
    """
    INP:
        audio = numpy array of the audio signal
        chunk_size = size of each chunk
    OUT:
        chunks = list of audio chunks
    """
    chunks = []
    for i in range(0, len(audio), chunk_size):
        chunks.append(audio[i:i + chunk_size])
        
    return chunks




def chunk_generator(set, chunk_size):
    """
    INP:
        set = "train" or "test" or "validation"
        chunk_size = size of each chunk
    OUT:
        a single chunk of mix and drums
    """

    set = musdb.DB(root='C:/Users/toma/OneDrive/Documents/visual studio code/data/MUSDB18', subsets=set) 
    #does not load dataset into memory just creates a list of track objects 
    
    tracks = list(set)
    np.random.shuffle(tracks)

    for track in tracks:
        mix = track.audio
        drums = track.targets['drums'].audio

        mix_mono = np.mean(mix, axis=1)
        drums_mono = np.mean(drums, axis=1)

        for start in range(0, len(mix_mono) - chunk_size + 1, chunk_size):
            yield mix_mono[start:start + chunk_size], drums_mono[start:start + chunk_size]

    