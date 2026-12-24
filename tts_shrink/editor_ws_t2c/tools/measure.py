"""python tools/measure.py <cuts.json>            score a cuts file (apply_cuts format)
python tools/measure.py shrink.py <fraction>     score shrink(state, config, fraction) from your shrink.py

Speaks the practice sentences with the modified model and prints: Farsi CER, speaker similarity to the
voice prompt, (Target 1) the share of English words a recognizer still finds, the parameter count, the
fraction of the fixed-voice model, how many clips ran into the length cap, and 8 sample transcripts.
Budget: 60 calls per run, logged by the harness outside this folder. Each call takes several minutes."""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
H = json.loads((HERE / "_harness.json").read_text(encoding="utf-8"))


def main():
    if len(sys.argv) not in (2, 3):
        raise SystemExit(__doc__)
    args = [str(Path(sys.argv[1]).resolve())] + sys.argv[2:]
    r = subprocess.run([sys.executable, "-m", "tts_shrink.measure_cli", "--ws", str(HERE.parent), *args],
                       cwd=H["repo"])
    sys.exit(r.returncode)


if __name__ == "__main__":
    main()
