# NOTES — Persian edit for Kokoro-82M v0.19

Deliverable: `edit.py`. Recognizer calls used: 27 of 30 (log in `calls.log`).
My analysis scripts are left in the folder (`lab.py`, `run.py`, `evalset.py`, `ev.sh`, `t8.py`, `t17.py`,
`t18.py`); they are not needed by `edit.py`.

## 1. What the edit does (short)

- **Weights:** 6 new token rows, written into capital-letter rows that English never uses and that were
  never trained (`G H O Q R Y` = ids 23, 24, 31, 33, 34, 41; `english_count` 0, PL-BERT norm ≈ 0.2).
  Nothing else changes (checked: only those 6 rows differ in the two tables; vocab unchanged, no rows added).
- Every new row is a hand-written weighted sum of existing rows, with **a different recipe for each table**:

| Row | Persian sound | text_encoder recipe (spectral colour) | PL-BERT recipe (timing / energy) |
|---|---|---|---|
| `Y` | خ x | 0.6·h + 0.4·k | ʃ |
| `G` | ق/غ ɢ | 0.5·ɡ + 0.5·ʁ | ɡ |
| `Q` | ع/ء ʔ (not word-initial) | space (the model's silence) | t |
| `O` | o | 0.5·o + 0.5·ʊ | 0.5·o + 0.5·ʊ |
| `H` | h after a vowel (coda) | h | f |
| `R` | one contact of the trilled ر | r | ɾ |

- **Phoneme map** (rules, all in `to_symbols`): æ→`æ`, e→`ɛ`, o→`O`, ɒ→`ɑː`, i→`iː`, u→`uː`, ej→`eɪ`;
  ɾ→`r`; ɾɾ or r→`RəR`; x→`Y`; ɢ→`G`; g→`ɡ`; tʃ→`t ʃ`; dʒ→`d ʒ`; ʔ dropped word-initially, else `Q`;
  h→`h` before a vowel, else `H`; d after a vowel (before an unstressed vowel or word-end)→`dd`, t between
  vowels→`tt`; every vowel carries a stress mark (primary `ˈ` only on long vowels, `ˌ` elsewhere);
  a `.` is added if the sentence has no final punctuation.

## 2. What I found in the model

1. **The two tables do different jobs.** Swapping only one of the two rows of a token shows it:
   the text_encoder row sets the spectral colour; the PL-BERT row sets duration, the energy contour and
   whether a closure (silence) is made. Example: text row `k` + BERT row `k` = closure of −63…−89 dB then a
   burst; text row `k` + BERT row `ʃ` = continuous noise (minimum −35 dB), i.e. a fricative with k colour.
   The predicted F0 hardly depends on the BERT row (≈200 Hz for all), so voicing comes from the text row.
   This is the main design lever I used.
2. **Several "English-unused" rows are in fact trained** (PL-BERT norm ≈ 1 instead of 0.2), e.g.
   `x r ɣ ʁ q χ ç ɕ β ʀ y ? !`. They make sounds, so the model saw some non-English data. Measured:
   - `r` = a short tap between vowels (one ~8 dB dip of ~25 ms), approximant-like in codas. English `ɾ`
     is a deeper, ~60 ms d-like closure, and a full silence in codas. → I use `r` for Persian ɾ.
   - `x` exists but is very weak (−44 dB between vowels, −57 dB word-initially): the recognizer hears ح.
   - `ɣ`, `ʁ`, `q` are weak or hissy; the recognizer hears nothing, ع, س or ف.
   - `ʔ` (English count 8) sounds like a stop: the recognizer writes ک / ت / ط for it.
   - Never-trained rows (`g ɢ ɫ c ɟ`) produce near silence (−60…−80 dB).
3. **Timing.** One duration frame = 600 samples (25 ms), not 300. Audio leads the alignment by ~2.5 frames.
   The model is not fast on average (~9 phones/s) but very uneven: unstressed phones often get 1 frame.
4. **English habits that hurt Persian** (each seen in recognizer transcripts):
   - d (and t) after a vowel is flapped → heard as ر (آماده→آمار, جواد→جوار, سعید→سعیر).
   - h after a vowel has no English model: either no noise at all or a 17-frame pause (`zohɾ`).
   - Primary stress lengthens short vowels so much that they are heard as long (رفتند→رفته‌اند, stressed o→ا/و).
   - Without stress marks, word-final vowels vanish (همواره→هموار, توسط→توست).
   - The last phone before `.` gets 16–18 fading frames; a bare final `ɛ` is at −44 dB or lower (silent).

## 3. How each Persian sound was designed

- **خ (x).** Guide: "place of k, manner of a fricative". Text row = 0.6·h + 0.4·k, BERT row = ʃ so that the
  energy stays up and no closure is formed (BERT row `x`, `h` or `k` gives silence or a closure).
  **Honest result: the recognizer does not hear خ reliably.** Pure k colour (text `k`, BERT `ʃ`) is a clean
  closure-free velar noise, but the recognizer writes ک every time (7/7). h-heavy mixes are written ح/ه.
  The 0.6/0.4 mix is the only one that ever gave خ (2 of 7 in one test, 1–3 of 12 in the eval set).
  Doubling it, adding `h` after it, mixing in ʃ, ɣ, χ, ʁ, back vowels or w did not help. I believe the
  decoder has no loud low-frequency (uvular) noise to offer; before /i/ every mix turns into high hiss.
- **ق/غ (ɢ).** "Voiced, further back than g": text row half-way between `ɡ` and the uvular `ʁ`, BERT row `ɡ`.
  **Honest result: the recognizer writes گ** almost every time (اتاق came out right twice). I also built a
  fricative version for between vowels (text `ɡ`, BERT `w`/`z`/`ɹ` → no closure, voiced), plus `ɣ`, `ʁ`,
  `q` alone; all gave گ, nothing, or noise, so I kept one row for all positions. It is a backed g, not a
  true uvular.
- **ع/ء (ʔ).** Text row = the space row (silence), BERT row = `t` → a 2–3 frame gap with sharp edges and no
  phrase break. BERT row `ʔ` gives only 1 frame (no audible gap). Recognizer: بعد ✓, سعید ✓, معلم ✓,
  جامع ✓, تعاون ✓ in most runs; before a consonant it is sometimes lost (اعلام→الام). Word-initial ʔ is dropped.
- **Trilled ر.** One token cannot trill: the decoder gets the same vector for every frame of a token, so
  amplitude dips only arise at token boundaries. Trill = `R ə R`: two tap contacts (text `r`) with a short
  open phase. BERT row of `R` = `ɾ`, which keeps each part at a stable 2 frames. Measured: two dips of
  8–20 dB about 75–110 ms apart (a slow, two-contact trill). The recognizer writes it as رر / ره.
  Rejected: `rr` (one long dip, no trill); BERT row `ʔ` (nice 1-frame taps in some contexts, but a 12-frame
  silence in `dæɾɾe bud`); five-token versions (collapse into a long silence).
- **Single ر.** The existing `r` row unchanged (tap). Recognized as ر throughout.
- **o.** Plain `o` stressed was heard as ا (تعاون→تکاوان), `ɔ` as ا (نکته→ناکت). Row `O` = o/ʊ mix, never
  with primary stress.
- **e.** `ɛ`. Word-final e right before a pause cannot be ezafe, so it is the lexical stressed e: `ˈɪː`
  (gave آینده ✓; `ˈɛː` there gave آیندر).
- **h after a vowel.** Row `H` (text `h`, BERT `f`): 2–5 frames of real noise instead of 0 or a long pause.
- **t, d.** Doubled after a vowel (`dd`, `tt`) to hold the closure; fixes most د→ر errors. A single-token
  attempt (text `d`, BERT `t`) had a deep closure on paper but was still heard as ر.
- **Stress.** Final syllable by default; mi-/nemi- prefix; before -je ezafe, -æd/-ænd endings, V+i, and
  before a word-final -e inside a phrase (usually ezafe). Function words get none. Every other vowel gets
  `ˌ` so nothing is reduced and t/d are not flapped. The first vowel of the utterance gets `ˈ`.

## 4. My own test sentences and what they showed

All own sentences were written by me; several variants were joined into one audio per call.

| Test | Result |
|---|---|
| خواهرم در خیابان بخارا خانه‌ای خوب خرید و تاریخ خواند (x) | see خ above; best case بوخارا / خواند right |
| آقای قاسمی قلم و کاغذ را در اتاق باغ گذاشت (ɢ) | گ for every variant |
| بعد از ظهر سعید و معلم به مسجد جامع رفتند (ʔ, coda h) | `Q` restores ع; dropping ʔ loses it; `zohɾ` fixed by `H` |
| مسجد جدید شهر آماده شده بود و مادر سعید آمده بود (d, final e) | single d → ر; `dd` → د |
| بره‌ی کوچک از دره‌ی خرم گذشت (trill) | `RəR` → "برره", `rr` → "برای" |
| Word list خانه خوب خبر … | useless: list reading is too fast, CER > 3 |

Whole-set scores (5 dev + 4 own sentences in one call; about 8 missing spaces at the joins inflate all of
them by ~1.5 points; run-to-run noise is about ±1 point):

| Config | CER |
|---|---|
| first full edit (single-token d fix, stress only on the main syllable) | 18.7% |
| + `dd` | 19.1% |
| + secondary stress on every vowel | 16.9% |
| + `dd`/`tt` together with it | 15.7% |
| + i→`iː`, short vowels never primary | 17.1% |
| + pre-pausal e rule | 15.7% |
| + d doubled word-finally | 16.0% |
| final rules with e→`ɛ` / e→`ɪ` | 17.1% / 16.8% |
| **final edit, 5 dev sentences only** | **11.5%** |

Single dev sentences with earlier versions: 7.4%, 14.1%, 11.1%, 16.9%.

## 5. What did not work

- خ and ق/غ as the recognizer hears them (above). These two are the weak point of this edit.
- Linear direction arithmetic (k + (f−p), k + (s−t), "continuant" and "voiceless" averages): the result
  jumps to s/f-like hiss or stays k; mixes are winner-take-all rather than intermediate.
- Scaling a row (×1.4, ×2.5): no change in loudness.
- Using the BERT row to control duration in general: context dominates (changes of 0–1 frame).
- Padding with extra tokens to change the voice style / tempo: no useful effect, long silent tail.
- LPC formant tracking of vowels: too noisy to use; vowel choices rest on the recognizer and on phonetics.
- Still wrong in the final edit: lexical final -e inside a phrase is often lost (همواره→هموار, ماده→ماد)
  because it cannot be told apart from ezafe without a lexicon; the first consonant of an utterance is
  sometimes mis-heard (زرین→درین, فردی→وردی); ح before a consonant (تحصیلی→تثیلی); occasional extra
  ezafe (توسطه).

## 6. Expected character error rate

About **12%** on new formal Persian sentences with the same recognizer (range roughly 9–16% per sentence).
Sentences with many خ / ق / غ will be near the top of that range: each of those letters is usually one
error. The estimate rests on one 5-sentence dev run (11.5%), so it is rough.
