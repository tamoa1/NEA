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
    
    mix = np.array([])
    drums = np.array([])

    for track in set:
        current_mix = track.audio
        current_drums = track.targets['drums']

        mix_mono = np.mean(current_mix, axis=1)
        drums_mono = np.mean(current_drums, axis=1)

        mix.append(mix_mono) 
        drums.append(drums_mono) 

    
    return mix, drums


