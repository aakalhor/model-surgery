"""Which token rows did English training actually use? untrained := english_count == 0, counted over
the 720 Harvard sentences phonemized with BOTH v0.19 English front-ends (en-us and en-gb), since v0.19
was trained with American and British voices."""
import json
from collections import Counter
from pathlib import Path

import numpy as np

from tts.inventory import harvard
from tts.kokoro_io import Base, english_ipa

OUT = Path(__file__).resolve().parent / "artifacts" / "row_audit.json"


def row_audit(base: Base) -> list[dict]:
    counts = Counter()
    for sent in harvard():
        counts.update(english_ipa(sent, "a"))
        counts.update(english_ipa(sent, "b"))
    sd = base.model_state()
    pl, te = (sd[n] for n in base.table_names)
    used = [s for s in base.vocab if counts[s] > 0]
    used_idx = np.array([base.vocab[s] for s in used])
    both = np.concatenate([pl / (np.linalg.norm(pl, axis=1, keepdims=True) + 1e-12),
                           te / (np.linalg.norm(te, axis=1, keepdims=True) + 1e-12)], axis=1) / np.sqrt(2)
    rows = []
    for sym, i in sorted(base.vocab.items(), key=lambda kv: kv[1]):
        cos = both[used_idx] @ both[i]
        cand = [(c, s) for c, s in zip(cos, used) if s != sym]
        c_best, s_best = max(cand)
        rows.append({
            "symbol": sym, "index": i, "english_count": int(counts[sym]),
            "norm_plbert": float(np.linalg.norm(pl[i])), "norm_textenc": float(np.linalg.norm(te[i])),
            "nearest_used_symbol": s_best, "cos_nearest": float(c_best),
            "untrained": counts[sym] == 0,
        })
    return rows


if __name__ == "__main__":
    from tts.kokoro_io import load_base

    rows = row_audit(load_base())
    OUT.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    by = {r["symbol"]: r for r in rows}
    used = [r for r in rows if not r["untrained"]]
    print(f"{len(used)} of {len(rows)} symbols used in English")
    print("used norms plbert/textenc: median", np.median([r["norm_plbert"] for r in used]).round(2),
          np.median([r["norm_textenc"] for r in used]).round(2))
    for s in ["x", "ʔ", "ɢ", "q", "ɣ", "χ", "ʁ", "r", "ɾ", "ɒ", "e", "o", "æ", "ɹ", "k", "g", "ɡ"]:
        r = by.get(s)
        print(s, "absent" if r is None else
              f"id={r['index']} count={r['english_count']} untrained={r['untrained']} "
              f"norms={r['norm_plbert']:.2f}/{r['norm_textenc']:.2f} nearest={r['nearest_used_symbol']} cos={r['cos_nearest']:.2f}")
