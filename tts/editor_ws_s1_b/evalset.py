"""evalset.py out.wav [k=v,...]  -> synthesizes the eval set (5 dev + 4 own sentences) as one wav, prints the joined text."""
import sys, json
import numpy as np, soundfile as sf
argv = sys.argv[:]; sys.argv = ["x"]
import run
OWN = [
 ("خواهرم در خیابان بخارا خانه‌ای خوب خرید و تاریخ خواند", "xɒhæɾæm dæɾ xijɒbɒne boxɒɾɒ xɒnei xub xæɾid væ tɒɾix xɒnd."),
 ("آقای قاسمی قلم و کاغذ را در اتاق باغ گذاشت", "ʔɒɢɒje ɢɒsemi ɢælæm væ kɒɢæz ɾɒ dæɾ ʔotɒɢe bɒɢ gozɒʃt."),
 ("بعد از ظهر سعید و معلم به مسجد جامع رفتند", "bæʔd ʔæz zohɾ sæʔid væ moʔællem be mæsdʒede dʒɒmeʔ ɾæftænd."),
 ("مسجد جدید شهر آماده شده بود و مادر سعید آمده بود", "mæsdʒede dʒædide ʃæhɾ ʔɒmɒde ʃode bud væ mɒdæɾe sæʔid ʔɒmæde bud."),
]
dev = json.load(open("dev/dev.json", encoding="utf-8"))
items = [(x["text"], x["ipa_str"]) for x in dev] + OWN
over = dict(kv.split("=", 1) for kv in argv[2].split(",")) if len(argv) > 2 and argv[2] else {}
over = {k: (v == "True" if v in ("True", "False") else v) for k, v in over.items()}
chunks = []
for text, ipa in items:
    a, sym, dur = run.synth_variant(ipa, dict(over))
    print(sym, "%.1fs" % (len(a) / 24000), file=sys.stderr)
    chunks += [a, np.zeros(14400, dtype=np.float32)]
sf.write(argv[1], np.concatenate(chunks), 24000)
open(argv[1] + ".txt", "w", encoding="utf-8").write(" ".join(t for t, _ in items))
