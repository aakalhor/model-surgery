"""join.py out.wav a.wav b.wav ... : concatenate wavs with 0.4 s pauses (trim long silences)"""
import sys, numpy as np, soundfile as sf
parts = []
for p in sys.argv[2:]:
    a, sr = sf.read(p, dtype="float32")
    e = np.abs(a) > 0.01 * np.abs(a).max(); idx = np.where(e)[0]
    a = a[max(idx[0] - 2400, 0): idx[-1] + 3600]
    parts += [a, np.zeros(9600, np.float32)]
sf.write(sys.argv[1], np.concatenate(parts), 24000)
