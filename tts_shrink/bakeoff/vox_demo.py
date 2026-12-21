"""Showcase of VoXtream3's abilities in the chosen voice (female Farsi FLEURS-R prompt), plus a few other voices.
Run under data/raw/venv_vox with PYTHONPATH=. ; resumes (skips clips already written)."""
import itertools, json, time
from pathlib import Path
import numpy as np, soundfile as sf, torch
from tts_shrink.bakeoff.vox_setup import g_, SR, ASSETS
from tts_shrink.bakeoff.common import OUT
from tts_shrink.bakeoff.prompts import prompts

P = prompts(); FEM, MAL = Path(P["female"][0]), Path(P["male"][0])
FA = "سلام! من یک دستیار صوتی هستم و می‌توانم هر متنی را که بنویسید، با صدای طبیعی برایتان بخوانم."
LONG = ("روزی روزگاری در شهری کوچک در کنار دریا، پیرمردی زندگی می‌کرد که هر صبح پیش از طلوع آفتاب به ساحل می‌رفت. "
        "او تورش را آرام در آب می‌انداخت و به صدای موج‌ها گوش می‌داد. مردم شهر می‌گفتند که او با دریا حرف می‌زند. "
        "یک روز پسر کوچکی از او پرسید: پدربزرگ، دریا به تو چه می‌گوید؟ پیرمرد لبخندی زد و گفت: "
        "دریا می‌گوید صبور باش، هر چیزی زمان خودش را دارد. از آن روز پسرک هر صبح همراه پیرمرد به ساحل می‌رفت، "
        "و سال‌ها بعد، وقتی خودش پیر شد، همین داستان را برای نوه‌هایش تعریف کرد.")
CROSS = {"en": "This voice was recorded in Persian, and now it is speaking English.",
         "de": "Diese Stimme wurde auf Persisch aufgenommen und spricht jetzt Deutsch.",
         "fr": "Cette voix a été enregistrée en persan et parle maintenant français.",
         "ar": "هذا الصوت سُجّل باللغة الفارسية، وهو الآن يتحدث العربية.",
         "tr": "Bu ses Farsça kaydedildi ve şimdi Türkçe konuşuyor.",
         "ru": "Этот голос был записан на персидском, а теперь говорит по-русски.",
         "hi": "यह आवाज़ फ़ारसी में रिकॉर्ड की गई थी, और अब यह हिंदी बोल रही है।",
         "cmn": "这个声音是用波斯语录制的，现在它在说中文。"}
SWITCH = [("fa", "امروز صبح یک جلسه درباره‌ی"), ("en", "machine learning"), ("fa", "داشتیم و قرار شد پروژه را تا"),
          ("en", "next Friday"), ("fa", "تحویل بدهیم.")]
D = OUT / "vox_demo"; D.mkdir(parents=True, exist_ok=True)
meta_p = D / "meta.json"; meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}

def run(name, *a, **k):
    if (D / f"{name}.wav").exists() or name in meta: return
    try: _run(name, *a, **k)
    except Exception as e:
        meta[name] = {"desc": k.get("desc", ""), "error": f"{type(e).__name__}: {e}"[:300]}
        meta_p.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8"); print(name, "FAILED", e, flush=True)

def _run(name, prompt, text, lang="fa", rate=None, desc="", stream=False):
    torch.manual_seed(0); t0 = time.time(); first = None; frames = []
    for f, _ in g_.generate_stream(prompt_audio_path=prompt, text=text, language=lang, speaking_rate=rate):
        if first is None: first = time.time() - t0
        frames.append(f)
    el = time.time() - t0; a = np.concatenate(frames); sf.write(D / f"{name}.wav", a, SR)
    meta[name] = {"desc": desc, "lang": lang, "text": text if isinstance(text, str) else (" ".join(t for _, t in text) if isinstance(text, list) else FA),
                  "audio_s": round(len(a) / SR, 2), "gen_s": round(el, 2), "first_audio_s": round(first, 3), "stream": stream}
    meta_p.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8"); print(name, meta[name]["audio_s"], "s", flush=True)

run("fa_basic", FEM, FA, desc="Farsi, the chosen voice")
for r in (2, 4, 6): run(f"rate_{r}", FEM, FA, rate=itertools.repeat(float(r)), desc=f"Speaking rate fixed at {r} syllables/second")
ramp = itertools.chain((2.0 + 4.0 * i / 60 for i in range(60)), itertools.repeat(6.0))
run("rate_ramp", FEM, FA, rate=ramp, desc="Speaking rate changing while it speaks: 2 → 6 syllables/second")
for l, t in CROSS.items(): run(f"cross_{l}", FEM, t, lang=l, desc=f"Same Farsi voice speaking {l}")
run("switch", FEM, SWITCH, lang="fa", desc="Farsi sentence with English words mixed in")
run("long", FEM, LONG, desc="Long-form Farsi story (one call)")
def words():
    for w in FA.split(" "): yield w + " "
run("stream_words", FEM, words(), desc="Full streaming: text fed word by word, as an assistant would write it", stream=True)
run("voice_fa_male", MAL, FA, desc="Other voice: Farsi male prompt")
run("voice_en_female", ASSETS / "english_female.flac", FA, desc="Other voice: English female prompt speaking Farsi")
run("voice_en_male", ASSETS / "english_male.flac", FA, desc="Other voice: English male prompt speaking Farsi")
print("done")
