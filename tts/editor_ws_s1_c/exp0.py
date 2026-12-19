import numpy as np, json
from lab import *
L = Lab()
# check frame size: full durations including pads
import kokoro_ws as K
a, d = L.say(list("hælˈoʊ wˈɜːld."), "t_en.wav")
print(len(a), d.sum(), d, len(a)/d.sum())
