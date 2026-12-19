"""python tools/english_ipa.py "<text>": the unedited model's own English phonemes."""
import sys

import kokoro_ws as K

print(K.english_ipa(sys.argv[1]))
