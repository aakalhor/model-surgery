# Notes: Persian by a hand-designed token-table edit of Kokoro-82M v0.19

Deliverable: `edit.py`. It writes 8 token rows that English never uses (`x ɢ ʁ r ɽ ɭ ! ?`, ids 66, 94,
128, 60, 129, 104, 5, 6) in both token tables and returns a rule-based `phoneme_map`. No row is added,
no other weight changes (`check.py` verifies: only rows with `english_count == 0` differ). Every row is a
hand-written linear recipe over rows English already uses; all coefficients are in `CFG["rows"]`.
Nothing was fitted, no optimizer, no regression. `edit.py` imports numpy only and reads no files.

Recognizer budget used: 26 of 30 calls.

## 1. What I found in the model

- **The two tables do different jobs.** The PL-BERT row (B) feeds the duration / pitch / energy
  predictor. The text-encoder row (T) feeds the decoder's spectral content. So a new sound can take its
  timing and voicing from one English sound and its colour from another. I use this for خ (B = ʃ, a long
  voiceless fricative; T = an h-based recipe) and for the trill opening (B = tap, T = schwa).
- **Text-encoder rows of unused symbols are untrained noise** (norm about 22-25 like every row, cosine to
  any used row below 0.4), so every Persian-only sound has to be built, not found.
- **Audio leads the nominal token boundaries by about 2 frames** (1 frame = 600 samples here). All my
  segment measurements shift by 1200 samples.
- **Linear recipes mostly stay inside the English sound inventory.** Over about 60 hand-written recipes
  for خ, no blend produced the loud 1-2 kHz frication of a real Persian خ. In the dev recordings خ is
  about 70 ms, as loud as -25 dB re. the vowel peaks' -17 dB, with 70 % of its energy at 0.8-2.5 kHz
  (centroid about 1.1 kHz). The best the decoder gave was h-like noise at -36 to -40 dB.
- **The model flaps a single t/d between vowels on its own**, whatever the stress marks say
  (`ætɛ`: 0-25 ms closure, never below -39 dB; p/k in the same frame: 60 ms, -63 dB). Written twice
  (`tt`, `dd`) it makes a full stop (75 ms, -75 dB for t). The recognizer heard single t/d as ر
  (ساعت → ساعره, ماده → مار).
- **The `ʔ` token is a hard stop** to the recognizer (heard as ک / ت / د), so it is not used.
- **English habits that showed up as recognizer errors:** æ raised before n/m (من → میان, چند → چین);
  dark l in the coda heard as و (پل → پوو); word-initial ɹ heard as و or ب (lip rounding); coda h
  dropped (تهران → تران); `ɔ` for /o/ heard as ا; a secondary stress mark shortens a short word
  (`ɹˌɑː` 100 ms vs `ɹɑː` 125 ms vs `ɹˈɑː` 125-150 ms).
- `!` and `?` have `english_count` 0. No punctuation row (or blend of `,` and `.`) raises the final
  pitch, so there is no learned question rise to borrow.

## 2. The Persian sounds

| Persian | Tokens | Why |
|---|---|---|
| p b k f v s z ʃ ʒ m n j, g | same English tokens (g → ɡ) | shared |
| tʃ, dʒ | t ʃ, d ʒ | as English; a doubled affricate is `t t ʃ` (one long closure) |
| t, d between vowels | `tt`, `dd` | stops the English flap (measured above) |
| æ | `æ`; before n/m `ɐ` | `ɐ` avoids English æ-raising (من ✓ with `ɐ` and `a`, مان with `ʌ`) |
| e | `ɛ`; e+j before a consonant → `eɪ` | قیمت, خیلی lost the glide with `ɛ j` |
| o | `ʊ` | `ɔ` → heard ا, `o` and `oʊ` were worse (شد → شاد / شورد) |
| ɒ | `ɑː` | |
| i, u | `i`, `uː` | |
| h before a consonant | `hh` (single `h` before a fricative) | single coda h is dropped; `hh` before s was heard as ش / ک |
| l not before a vowel | new row `ɭ`: T = 1.5·l − 0.5·w + 0.7·(ɛ − ʊ), B = l | light l = l minus velarisation, plus front colour |
| ʔ | word-initial: nothing; V_C and final: lengthen the vowel (`ː`); V_V and C_V: nothing | Tehran-style; بعد ✓, معلم ✓ |

### خ /x/ — row `x`
T = 2·h + ɔ + (k − t), B = ʃ.
Reasoning: manner of h (voiceless, no closure), doubled to keep it h-like after the other terms are
added; `(k − t)` moves the place from alveolar to velar without adding k's closure; `ɔ` adds back-vowel
colour, which raised the 0.8-2.5 kHz share of the noise (26-64 % against 8-17 % for plain h); B = ʃ gives
a long voiceless fricative slot (2-4 frames) instead of h's short one.
What the recognizer said (8 خ in one sentence, per variant): `0.5k+0.5h` → ک almost everywhere;
`2h`, B = h → ه everywhere; `2h+(k−t)`, B = ʃ → 3 خ, 2 ک, 3 ه; more `(k−t)` → more ک;
final recipe → 3 خ, 0 ک, rest ه/ح. In later sentences: سختی, خانه, ساخت, خوانده‌اند ✓; خود, خیلی, تاریخی → ه/ح.
**Honest status: about half of خ are heard as خ, the rest as h. It is a fricative at the right place but
too quiet.** It works best before t and before ɒ.

### ق / غ /ɢ/ — rows `ɢ` and `ʁ`
- Between vowels, not starting the stressed syllable → `ʁ`: T = ɡ + 0.5·(v − b) + 0.5·(ð − d), B = ɡ.
  "Voiced stop → voiced fricative" direction taken from two English pairs and applied to ɡ.
  اتاق was heard as اتاق / اتاغ in all 9 variants that used this row, but plain ɡ there was also heard
  as ق (تاق, 2 of 2), and منطقه with this row was heard as من تگ. So ق in that position is mostly
  recognized, and I cannot show the row is the reason.
- Elsewhere → `ɢ`: T = 1.5·ɡ − 0.5·d (extrapolate alveolar → velar one step further back), B = ɡ.
  **This is heard as گ.** Nothing I tried for the stop was heard as ق: back-vowel colour, ɡ/ʔ blends,
  ɡ/k blends (those turned into ک or vanished), the fricative row word-initially (dropped or ز).
  I kept the principled recipe that is at least a clean voiced back stop.

### Trilled ر — row `r`, sequence `ɾ r ɾ`
`r` is an opening between taps: T = ə (sounds like a neutral vowel), B = ɾ (timed like a tap, 1-2 frames).
A doubled `ɾ ɾ` (or `r`) becomes tap + opening + tap. Envelope at 2.5 ms steps: 2-3 dips of 5-20 dB
about 55-90 ms apart, voiced throughout. Alternatives measured: `ɾɾ` sometimes two taps, sometimes one
long d-like closure (−60 dB for 50 ms); `ɾɾɾ` always one long closure; five tokens `ɾrɾrɾ` has
110 ms between taps and sounds like "rərərə". The recognizer wrote دره as درره and اره as عرده: it hears
a long / double r. The tap rate (about 12-18 Hz) is slower than a real trill (25-30 Hz); one frame is
25 ms so the model cannot go faster.

### Single ر
- Between vowels before an unstressed vowel → English flap `ɾ` (وزیر, برای, گذراند ✓).
- Everywhere else → row `ɽ`: T = 1.5·ɹ − 0.5·w, B = ɹ (English r without lip rounding).
  The flap outside its English position was heard as ت / د (رفاه → تفه, وزیر → وزید, شروع → شتیو).
  Plain ɹ was heard as ر mostly but as و / ب word-initially (رضا → وضا / بضال); the de-rounded row gave رضا ✓.
  **This is an approximant, not a tap.** I chose intelligibility here.

## 3. The map (prosody)
- Stress mark `ˈ` before the vowel of: the last syllable; the second-last if the word ends in -e
  (ezafe, 16 of 20 such dev words); the first syllable of mi-/nemi- verbs with 3+ syllables. One-syllable
  words are stressed except væ, dæɾ, be, ke, ʔæz and bare ezafe. No secondary stress anywhere.
- Doubled consonants are written twice (longer closure / friction).
- `?` and `!` rows are copies of `.`. Yes/no questions (a `?` with no question word) put the stress of the
  last word on its final syllable; this is the only "rise" available and I did not verify it helps.

## 4. Checks I wrote (recognizer calls) and what they showed
Several variants of one sentence were synthesized and joined into one wav per call.

| Call | Text | Tested | Result |
|---|---|---|---|
| 1 | dev 644-38 + 646-82 | first map | CER 0.149; x → ه, ʔ token → ک/ت/د, ɔ → ا, initial flap → ت |
| 2 | رفاه اجتماعی و تعاون بعد از اعلام معلم توسط وزیر شروع شد | ʔ rule, o, initial r | ʊ and ɹ best; "natural" ʔ rule |
| 3 | توسط مدیر ساعت هفت ماده بیست را نوشتند | stress amount | no stress variant stopped t/d → ر |
| 4-8 | خواهر خوب من خانه را خیلی سخت ساخت و آخر خندید | 20 خ recipes | see خ above |
| 9 | dev 652-93, 646-38, 646-133 | state so far | CER 0.139 |
| 10 | من چند ردیف بلند را به هزار تومان خریدم | æ before nasal, uː, iː | `ɐ` ✓ |
| 11, 24 | رضا روز (ردیف را دید و) در راه رشت رفت و برگشت | r variants | flap blends worse; de-rounded ɹ best |
| 12-14 | آقای قاسمی قبل از غروب قند و قهوه را در اتاق باغ قرار داد | 12 ق recipes | ق/غ heard only in اتاق (post-stress, between vowels); گ elsewhere |
| 15, 20, 21, 25, 26 | 13 new sentences | overall | 0.107, 0.236, 0.128, 0.143, 0.109 |
| 16 | تهران شهر مهمی است و قیمت تحصیل در مشهد خیلی بهتر شد | coda h, ej | `hh` ✓ (not before s), `eɪ` ✓ |
| 17-19, 22 | تحصیل در اصل مثل پل و گل است اما فصل سال اول دره را بست; در شمال فیلم سال را دیدیم و پل اول اصل بود | coda l, trill | release vowel heard as ی / و; `ɭ` recipe best |
| 23 | dev 644-38, 646-82, 652-93 | final-but-one config | CER 0.120 |

Minimal-pair style contrasts read off the transcripts: خ vs ه vs ک (calls 4-8), ق vs گ (12-14),
ر vs ت vs و (2, 11, 24), ل vs و (17-22), single vs doubled ر (17-19, 25), t/d vs ر (3).
Acoustic checks without the recognizer: `exp10/11` (flapping, doubled stops), `exp13/16` (خ grids),
`exp25/26` (trill envelopes), `exp33` (stress mark vs duration), `exp5` (خ in the dev recordings).

## 5. What did not work
- Any k-weighted blend for خ (heard as ک); scaling h (still ه); ʃ-based recipes (sibilant, would be ش);
  "whispered vowel" (T = a vowel, B = a fricative): unvoiced but hissy, not low-frequency.
- A stop that is heard as ق.
- Anti-flap rows (`t + 0.5(t − ɾ)`, `t + 0.5(t − d)`, 1.3·t): still flapped. Stress marks: no effect.
- A vowel release after coda l (heard as an extra ی or و). Coda l is still often lost after ɒ (شمال → شما).
- Final unstressed -e is often too short to be heard (گذشته → گذشت); I found no safe fix because ezafe -e
  (not written) looks the same to the map.
- A question rise from punctuation rows.
- Known remaining errors: خود → هد, تعاون → طاون (hiatus merges), b+h → پ (صبح), u after d fronted
  (دوستانم → دیوستانم), r before a stressed vowel sometimes و (برنج → بونج).

## 6. Expected character error rate
With this recognizer, on new formal Persian sentences: **about 0.14** (I expect 0.10-0.20 per sentence
set). Basis: 0.120 on three dev sentences and 0.107-0.143 on four of five held-out sets with the late
configs; the 0.236 set was before the stress and affricate fixes and was not re-run. Caveats: the last
two row changes (`ɭ` front colour, `ɽ`) were each checked on one sentence only; my joined-wav scoring
adds a few boundary errors; the scorer counts ZWNJ as a space, which the recognizer rarely writes.
Sentences dense in ق or خ will be worse (0.14 on the one I tried, 0.25-0.35 on the stress-test lists).

## 7. Files
`edit.py` (deliverable), `NOTES.md`, `check.py` (row / map sanity), `lab.py` + `exp*.py`, `say.py`,
`join.py` (analysis only, not needed by `edit.py`), `check.wav` (final confirmation run through
`tools/synth.py --edit edit.py`).
