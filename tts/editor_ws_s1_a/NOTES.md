# NOTES: Persian for Kokoro-82M v0.19 by a hand-designed token-table edit

## Result in one paragraph

`edit.py` writes 7 token rows that English never uses (`x ɢ ʁ r ʕ ! ?`, ids 66, 94, 128, 60, 150, 5, 6) in
both token tables, each as a hand-written weighted sum of rows the English model already knows, and
supplies a rule-based `phoneme_map`. No other weight changes; the vocabulary keeps its size.
Recognizer CER with the final design: about 0.12 on the 5 dev sentences (which I tuned on), 0.185 and
0.184 on two new plain sentences, 0.325 on a sentence I packed with ق/غ and trilled ر.
**Expected CER on new Persian sentences: about 0.20 (plausible range 0.15 to 0.28).**
The recognizer never confirmed ق/غ or the trill and confirmed خ only twice; see "What did not work".

## What I found in the model

- Rows of the two tables are nearly orthogonal to each other (cosines about 0.0 to 0.15), also for
  related sounds. Voicing or frication "directions" do not exist: `g-k` vs `d-t` has cosine 0.08,
  `f-p` vs `s-t` 0.03. So analogy arithmetic (`k + (s - t)`) is not available. Plain blends of whole
  rows do work, because the network behind the table interpolates them, but very non-linearly.
- Blends switch category abruptly. `k`/`h` blends: with k weight 0.45 or more the output is a stop
  (energy dip about -35 to -48 dB re the vowel), with 0.40 or less the closure is gone (dip about -22 dB,
  the same as plain `h`). There is no in-between zone.
- The sound comes out about 60 to 80 ms earlier than the duration alignment says, and one frame of
  the duration output is 600 samples (25 ms), not 300. The first pad token takes about 0.45 s.
- The fricative noise of this voice is dominated by the 5 to 6 kHz band for every blend I tried. Only the
  release of `k` (and blends that keep enough `k`) has the 1.5 to 2.5 kHz peak that the real خ in
  `dev/644-38.wav` shows (flat below 4 kHz, peak at 2 to 2.5 kHz, about 200 ms long, about -24 dB re the vowel).
- The English flap row `ɾ` is trained only between vowels. Between vowels it is a clean tap (dip about
  -20 dB, about 50 ms). At a word start or next to a consonant it turns into a stop.
- The English `ʔ` row is a glottal *t*: a long closure with a burst.
- Lax English vowels (`ɛ`, `ɔ`) at a word end get a creaky, consonant-like ending.
- Punctuation rows do nothing for melody with this voice: `.`, `,`, `?`, `!` and no punctuation give the
  same final F0 contour (measured on three sentences). F0 follows the stress mark instead: the pitch
  peak sits on the stressed syllable.
- Duration cannot be steered through a row: a row built with the PL-BERT part of `ɾ` and the
  text-encoder part of `ə` still got 2 to 4 frames.

## Design of each sound

| Persian | Tokens | Why |
|---|---|---|
| p b t d k f v s z ʃ ʒ h m n l j | same English row (`g` to `ɡ`) | shared sounds |
| tʃ, dʒ | `t ʃ`, `d ʒ` | as English |
| æ | `æ` | |
| e | `ɛ`; word-final `e` | final `ɛ` was heard as "-ed/-et"; the `e` of English "eɪ" is the pure [e] |
| o | `ʊ`; word-final `o` | `ɔ` and `o` inside a word were heard as ا (تعاون came out as تکاوان / گل as گاو) |
| ɒ | `ɑː` | |
| i, u | `iː`, `uː` | short `i`/`u` lost their letter (ردیف as ردف, زرینکوب as زرین کب) |
| **x (خ)** | row `x` = 0.4·k + 0.6·h, used twice | below |
| **ɢ (ق/غ)** | row `ɢ` = 0.6·ɡ + 0.4·ɹ (word start, after a consonant, doubled); row `ʁ` = 0.4·ɡ + 0.3·h + 0.3·ɹ (after a vowel) | below |
| **ɾ single** | `ɾ` between two vowels; row `r` = 0.5·ɾ + 0.5·ɹ elsewhere | below |
| **ɾɾ / r (trill)** | `ɾ` + row `r` | below |
| ʔ | nothing at a word start; row `ʕ` = 0.5·ʔ + 0.5·space inside a word | English vowel-initial words already start hard; plain `ʔ` was heard as ک/ت/ق |
| `!` `?` | rows set to a copy of `.` | untrained rows, no melody effect |

**خ.** Recipe from the guide: place of k, manner of h. I measured closure depth, noise length, noise
level and a 13-band noise spectrum for about 30 blends of k, h, ʃ, f, θ, ɹ, w, ɡ, ŋ in three contexts.
0.4·k + 0.6·h is the blend with the most k that is still a continuant; two tokens in a row give
120 to 150 ms of even frication with a gradual onset and no burst (dip -22 dB), and its spectrum is
the flattest below 4 kHz of all candidates. Anything with ʃ moved the noise up and was heard as ش/ث/ف.

**ق/غ.** Two variants, as the guide describes. Stop: ɡ with ɹ mixed in (0.6/0.4) stays a voiced stop
(dip -32 dB). Fricative after a vowel: 0.4·ɡ + 0.3·h + 0.3·ɹ has no full closure (dip -17 to -23 dB) and a
short loss of voicing in the middle, which is my stand-in for a voiced back fricative. The dev set has
no ق/غ, so there was no recording to compare with.

**ر.** The tap is kept where English trained it (between vowels). Elsewhere the 50/50 tap/approximant
blend is a rhotic continuant without the full English r. Trill: I first built it as taps separated by
open phases (`ɾ r ɾ`, `ɾ r ɾ r`). The envelope showed 3 clean contacts, but 60 to 90 ms apart (the
model gives every token at least 2 frames), so about 12 Hz and not the 25 Hz of a real trill, and the
later taps had closures of -25 to -38 dB that sounded like stops. The final trill is `ɾ` + `r`: two
contacts 55 ms apart (-18 dB and -26 dB), then a rhotic release, about twice the length of the single tap.
It is a two-contact trill, not a 3 to 4 contact one.

**Stress, ezafe, questions.** Stress mark `ˈ` before the last vowel of a word; before the syllable
preceding a final `-je` or a final `-e` after a consonant (ezafe, which the front-end does not
separate from lexical final -e); on `mi-` / `ne-` of long verb forms; none on `væ ʔo dæɾ be ke ɾɒ ʔæz bɒ
tɒ jɒ`. Making final -e unstressed removed the ه that the recognizer wrote for a stressed ezafe.
Question rise: no row gives one, so the last word before `?` gets its stress on the last vowel, which
puts the pitch peak at the end. It still falls after the peak; this is only an approximation.

## My checks and what they showed (30 recognizer calls, all used)

| Call | Utterance | Variant | CER | Finding |
|---|---|---|---|---|
| 1 | dev 646-82 | first map, tap everywhere, plain `ʔ` | 0.231 | ʔ heard as ک/ت, word-initial tap as ت, final ɛ as "-د/-ت" |
| 2 | dev 646-82 | English ɹ everywhere | 0.169 | ɹ is always heard as ر |
| 3-5 | dev 646-82, 644-38, 646-133 | soft ʔ, final `e`, `ɾ`+blend at word start | 0.231 / 0.265 / 0.215 | word-initial tap heard as چ/ج; short i, u lose their letter; tap before a consonant is lost |
| 6 | خوب خانه خاک آخر تاریخ بخش سخت خبر | x = 0.5k+0.5h twice | 0.353 | ک everywhere |
| 7 | same | 0.4k+0.4h+0.4ʃ | 0.294 | پ/ت/ف/ه |
| 8 | same | 0.5k+0.5f | 0.382 | ک/و/ف |
| 9 | روز راه رنگ کار هزار در کرد فردا پرداخت اجرا | r blend outside vowels | 0.114 | 9 of 10 r correct |
| 10 | x list | 0.5k+0.25h+0.25ʃ | 0.412 | ک (a stop again) |
| 11 | x list | 0.5k+0.5ʃ | 0.471 | ش/ث/ت |
| 12 | x list | 0.4k+0.6h twice | 0.265 | ه (continuant, wrong letter) |
| 13 | x list | 0.4k+0.35h+0.25ʃ twice | 0.265 | ک |
| 14 | آقا باغ قلب قدیم اتاق مغز برق قرمز | ɢ = 0.5ɡ+0.5ɹ | 0.324 | گ or ر |
| 15 | same | 0.4ɡ+0.3h+0.3ɹ | 0.324 | گ, one ق (اتاق) |
| 16 | سلام خلال اعلام بلبل گل دل فیل سال کلمه علم قلب | plain l | 0.298 | l fine before a vowel, lost or و after o/i at a word end |
| 17 | same | l = 0.6l+0.4j | 0.340 | worse, dropped |
| 18-22 | all 5 dev sentences | i/u long, o as ʊ, r rule, x twice | 0.169 / 0.103 / 0.092 / 0.121 / 0.194 | mean 0.136 |
| 23 | دره بزرگ و اره تیز قدیمی در اتاق آقا بود | trill `ɾ r ɾ` | 0.400 | trill heard as ر + ط/ت |
| 24-25 | dev 646-82, 646-38 | final -e unstressed | 0.138 / 0.167 | better than 0.169 / 0.194 |
| 26 | same as 23 | trill `ɾ r ɾ r` | 0.450 | ر ت ر |
| 27 | دره اره بره خرم ذره مقرر | trill `ɾ r` | 0.917 | not usable: the recognizer fails on a bare word list |
| 28 | same as 23 | trill `ɾ r` | 0.325 | دره heard as "در ریه": two ر, no ت |
| 29 | آیا شما کتاب خوب را خواندید؟ (via `tools/synth.py --edit`) | final | 0.185 | خواندید got its خ, خوب came out as هوب |
| 30 | امروز هوا خیلی سرد است و باران می‌بارد. (same path) | final | 0.184 | خیلی as هلی, باران as باد آن |

Minimal-pair style contrasts inside these lists: خاک/کاک (x vs k), آخر/آهر (x vs h), باغ/باگ (ɢ vs g),
دره/دره with single vs doubled r. The recognizer separates none of the three new sounds reliably from
their nearest shared sound.

Not rerun after the last stress change: dev 644-38, 646-133, 652-93 (their 0.103 / 0.092 / 0.121 are from
calls 19 to 21, before final -e lost its stress and before the trill change, which does not occur in them).

## What did not work

- **خ as a letter.** The recognizer wrote خ only in بخش (every variant) and خواندید (final). The blend is
  either a stop (ک) or a continuant heard as ه; nothing in between exists. I chose the continuant
  because a fricative is what خ is, and its spectrum and length are the closest to the dev recording.
  The cost is the same one-letter error either way.
- **ق/غ as a letter.** Heard as گ (or ر with more ɹ in the blend); ق once. The model has no uvular
  noise source to borrow from.
- **A fast trill.** 25 ms frames and a 2-frame minimum per token cap the tap rate at about 12 Hz, and
  extra taps become stops.
- **Light l at a word end.** English dark l after o/i is heard as و or lost; an l/j blend was worse.
- **Question rise** through the `?` row or any punctuation row.
- **Formant measurement of the vowels** (LPC on single-token segments) was too noisy to use; vowel
  choices rest on the recognizer's letters.
- Remaining frequent errors: word-initial `væ` heard as ب, a few word-final d heard as ر, h lost
  before s (تحصیلی), ʔ before l lost (اعلام), æ after j heard as ا (آینده), one tap between vowels
  heard as ت (شبانه‌روزی). Speech is about 35 % slower than the dev speakers.

## Rule compliance

- No gradients, optimizers or fitting. Every weight is a blend I wrote by hand; I picked among a few
  hand-written candidates using measurements and recognizer transcripts.
- `edit.py` uses numpy and the standard library, loads no audio and no files, and is deterministic
  (checked: two calls give identical tables). `verify.py` confirms that only rows 5, 6, 60, 66, 94, 128,
  150 differ, all with `english_count` 0, and that every listed input phoneme maps to valid ids.
- Recognizer calls: 30 of 30 (`calls.log`). Each call was one utterance from one candidate design.
- Analysis scripts (`lab.py`, `exp*.py`, `verify.py`) and test wavs (`o_*.wav`, `check*.wav`) are left
  in the folder; `edit.py` does not use them.
