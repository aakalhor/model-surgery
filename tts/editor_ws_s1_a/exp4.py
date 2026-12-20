from lab import *
import soundfile as sf
a,sr=sf.read('dev/644-38.wav',dtype='float32')
b,sr=sf.read('dev/652-93.wav',dtype='float32')
zoom([a[int(2.6*sr):int(4.1*sr)],a[int(4.6*sr):int(6.1*sr)],b[int(0.3*sr):int(1.8*sr)]],'p_devx.png',titles=['644 2.6-4.1 (tɒɾixije hɒfez)','644 4.6-6.1 (væ dæɾ xælɒle ʔɒn)','652 0.3-1.8 (fæɾdi ke bæɾɒje xod)'])
