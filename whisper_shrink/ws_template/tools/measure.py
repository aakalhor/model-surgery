"""python tools/measure.py <cuts.json>            score a cuts file (apply_cuts format) on the practice clips
python tools/measure.py shrink.py <fraction>     score shrink(state, config, fraction) from your shrink.py

Prints CER, WER, parameter count, fraction of the original, and 10 sample transcripts.
Budget: 60 calls per run, logged by the harness outside this folder."""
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
    r = subprocess.run([sys.executable, "-m", "whisper_shrink.measure_cli", "--ws", str(HERE.parent), *args],
                       cwd=H["repo"])
    sys.exit(r.returncode)


if __name__ == "__main__":
    main()
