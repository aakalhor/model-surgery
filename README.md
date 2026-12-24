# model-surgery

**Weight-space capability grafting: a frontier model teaches a trained network a new skill by writing its weights by hand.**

**Started December 17, 2026 · Amirali**

Can a frontier language model read a trained neural network's weights and **write new weights directly**, with no training loop and little or no data, so that the network gains a skill it never had?

This repository records that question and the experiments, in public and dated, as the work happens.

## What we showed, in short

We took two small open networks that only knew English and asked Claude Fable 5.2 to teach them something new by editing their weights. It wasn't allowed to train them.

| Experiment | Before | **After Fable's hand edit** | Data the editor saw | Old skill |
|---|---|---|---|---|
| Digit recognizer learns **Persian** digits | 27.3% | **77.5%** | 5 photos per digit | English 98.8% → 98.8% |
| Digit recognizer learns **Devanagari** digits | 24.6% | **85.7%** (matches standard few-shot methods) | 5 photos per digit | English 98.8% → 98.8% |
| Digit recognizer learns **Chinese** numerals | 13.0% | **76.5%** | 5 photos per digit | English 98.8% → 98.8% |
| English text-to-speech model learns to **speak Persian** | 23.1% error | **10.6% error** (best of 3 runs; mean 13.4%) | 31 seconds of audio | English audio bit-identical (best run) |

And in the other direction, **shrinking**: Fable cut OpenAI's multilingual Whisper large-v3 (1.54 billion weights) down to a Farsi-only recognizer by removing parts, with no retraining. **All three runs stay within 1 point of the full model's Farsi error at 75% of the weights, and one run does at 66%** (6.6% vs 6.1% character error). At 50% the cut models still work (10.5–12.7%), while standard training-free pruning breaks completely, even when it gets the same vocabulary cut and bias formula Fable had. [Details below](#shrinking-whisper-to-farsi-december-20-2026).

The same for a model that speaks: Fable cut the multilingual text-to-speech model VoXtream3 down to one Persian voice. **All three runs keep full quality at 75% of the weights, and one run does at 71%** (4.4% vs 3.8% character error, same voice). Every standard pruning method fails at 75%. No recorded speech was used. [Details below](#shrinking-a-speech-generator-to-one-farsi-voice-december-24-2026).

There were no gradient steps, no optimizer and no fitting. Every edit is a short, readable Python program (`edit.py`) that a person can audit line by line.

One sentence from the speech experiment, as heard by a Persian speech recognizer. The sentence was written by a native speaker after the results were in, and isn't part of the test set:

> **Text:** آن را برای بازی‌های رایانه‌ای طراحی کرده و در این کنفرانس از آن رونمایی کرده است.
> **Before the edit (30% error):** تنها برای بازیهای تونتی طرحوهی کرده و دی تیم کنفرانس تزانتونویی کرده است
> **After Fable's edit (1.3% error):** آن را برای بازیهای رایانه‌ای طراحی کرده و در این کنفرانس از آن رونمایی کرده است

## Listen

**[Open the listening page](https://aakalhor.github.io/model-surgery/listen/)**: every example with players side by side and what the recognizer heard.

Or play single clips. Each link plays in the browser, and the number is the recognizer's error on that clip.

| Sentence | Before (unedited) | Naive baseline | **Fable's edit** | Real recording |
|---|---|---|---|---|
| آن را برای بازی‌های رایانه‌ای طراحی کرده و در این کنفرانس از آن رونمایی کرده است. (written by a native speaker, not in the test set) | [▶ 30%](https://aakalhor.github.io/model-surgery/listen/a/before_new1.wav) | [▶ 30%](https://aakalhor.github.io/model-surgery/listen/a/naive_new1.wav) | **[▶ 1%](https://aakalhor.github.io/model-surgery/listen/a/fable_new1.wav)** | — |
| اجرای قانون حمایت از حقوق افراد دارای معلولیت بود (test set) | [▶ 26%](https://aakalhor.github.io/model-surgery/listen/a/before_646-19.wav) | [▶ 12%](https://aakalhor.github.io/model-surgery/listen/a/naive_646-19.wav) | **[▶ 0%](https://aakalhor.github.io/model-surgery/listen/a/fable_646-19.wav)** | [▶ 0%](https://aakalhor.github.io/model-surgery/listen/a/real_646-19.wav) |
| آن وقت‌ها تعداد بچه‌ها به نسبت مساحت خانه خیلی بیشتر بود. (test set) | [▶ 21%](https://aakalhor.github.io/model-surgery/listen/a/before_650-68.wav) | [▶ 20%](https://aakalhor.github.io/model-surgery/listen/a/naive_650-68.wav) | **[▶ 2%](https://aakalhor.github.io/model-surgery/listen/a/fable_650-68.wav)** | [▶ 2%](https://aakalhor.github.io/model-surgery/listen/a/real_650-68.wav) |
| یا حرکت متفاوتی نداشت که بگم بغض کرده یا ناراحته. (test set, casual speech) | [▶ 38%](https://aakalhor.github.io/model-surgery/listen/a/before_653-76.wav) | [▶ 29%](https://aakalhor.github.io/model-surgery/listen/a/naive_653-76.wav) | **[▶ 4%](https://aakalhor.github.io/model-surgery/listen/a/fable_653-76.wav)** | [▶ 0%](https://aakalhor.github.io/model-surgery/listen/a/real_653-76.wav) |
| مدرسه استثنایی هست. انقلاب و به خصوص جنگ بر روی مدرسه و دانشگاه بسیار تأثیر داشت. (test set, typical sentence) | [▶ 18%](https://aakalhor.github.io/model-surgery/listen/a/before_650-118.wav) | [▶ 8%](https://aakalhor.github.io/model-surgery/listen/a/naive_650-118.wav) | **[▶ 2%](https://aakalhor.github.io/model-surgery/listen/a/fable_650-118.wav)** | [▶ 4%](https://aakalhor.github.io/model-surgery/listen/a/real_650-118.wav) |
| آیا قادرم یک تصویربردار حرفه‌ای باشم؟ (test set, ق still weak) | [▶ 44%](https://aakalhor.github.io/model-surgery/listen/a/before_657-44.wav) | [▶ 28%](https://aakalhor.github.io/model-surgery/listen/a/naive_657-44.wav) | **[▶ 17%](https://aakalhor.github.io/model-surgery/listen/a/fable_657-44.wav)** | [▶ 3%](https://aakalhor.github.io/model-surgery/listen/a/real_657-44.wav) |
| گاهی نیازمند تشکیل کارگروه تخصصی (test set, Fable worse) | [▶ 16%](https://aakalhor.github.io/model-surgery/listen/a/before_649-45.wav) | [▶ 22%](https://aakalhor.github.io/model-surgery/listen/a/naive_649-45.wav) | **[▶ 28%](https://aakalhor.github.io/model-surgery/listen/a/fable_649-45.wav)** | [▶ 0%](https://aakalhor.github.io/model-surgery/listen/a/real_649-45.wav) |

The hard sounds: [خار before](https://aakalhor.github.io/model-surgery/listen/a/before_pair01_khar.wav) · [خار after](https://aakalhor.github.io/model-surgery/listen/a/fable_pair01_khar.wav) · [کار after](https://aakalhor.github.io/model-surgery/listen/a/fable_pair01_kar.wav) · [قند after](https://aakalhor.github.io/model-surgery/listen/a/fable_pair10_ghand.wav) · [گند after](https://aakalhor.github.io/model-surgery/listen/a/fable_pair10_gand.wav)

The first three test sentences were picked to show large gains, the next is a typical one, and the last two are where the edit is weak. Scores on all 100 test sentences are in the findings below.

## Shrinking Whisper to Farsi (December 20, 2026)

The reverse question: can a frontier model take a big multilingual model and **cut out only the part you need**, a Farsi-only speech recognizer, by removing weights by hand, with no retraining?

- **Model:** OpenAI's [Whisper large-v3](https://huggingface.co/openai/whisper-large-v3), 1,543,490,560 weights, about 100 languages.
- **Test:** the 871 Persian clips of [FLEURS](https://huggingface.co/datasets/google/fleurs) test, which no editor ever heard. Score is character error rate (CER). The full model gets **6.07%**, so a cut model "passes" at **≤ 7.07%**.
- **Editor:** Claude Fable 5.2, three independent runs (a, b, c) with identical instructions. Each got the weights, activity statistics from 100 Persian practice clips plus 5 other languages, and **60 tries** to run practice audio through a cut model. Test audio was kept outside its folder.
- **Allowed:** removing layers, attention heads, feed-forward units and vocabulary rows, plus one fixed formula that folds a removed unit's average output into a bias. **Not allowed:** any training, fitting or least-squares repair. Every cut model was re-built twice to prove it's deterministic and audited tensor by tensor against the original.

![Farsi error against model size](whisper_shrink/artifacts/curve.png)

| Size kept | Run a | Run b | Run c | Best standard pruning | Activity pruning + Fable's free tools* | OpenAI's own smaller model |
|---|---|---|---|---|---|---|
| ~75% | **6.62%** ✅ | **6.44%** ✅ | **6.30%** ✅ | 6.70% ✅ (activity) | 7.44% | |
| 66% | | | **6.62%** ✅ | 100% (broken) | 74.9% (broken) | |
| 60–61% | | | 8.44% | 100% (broken) | 100% (broken) | |
| ~50% | 12.70% | 11.04% | 10.54% | 99.8–100% (broken) | 100% (broken) | whisper-medium, 49%: 13.30% |
| ~33% | broken | broken | broken | broken | broken | |
| ~25% | broken | broken | broken | broken | broken | |

\* The fairest control: activity pruning that also gets the vocabulary cut and the `ffn_mean` bias formula, the two "free" tools every Fable run used. We added it after an independent review pointed out the plain baselines didn't have them.

Full model 6.07%. OpenAI's **large-v3-turbo** (52%) gets 6.26%, but OpenAI **retrained** it after cutting its decoder from 32 layers to 4; nothing here was retrained. Runs a and b only prepared the four sizes asked for; run c added 66% and 61% on its own.

**What this shows:**
1. **Removal alone takes a quarter to a third of the model away while staying within the 1-point bar.** All three runs pass at 75%. Run c's 66% model passes too, though it is measurably worse than the full model: +0.55 points (95% CI +0.2 to +0.9), and it is one run, at a size that run chose for itself.
2. **Reading the network beats the standard recipes as soon as cuts get deep, and not only because of the bias formula.** At 75% Fable ties plain activity pruning and beats the version with its own free tools (7.44%; every run is better, 95% CIs all below zero). At 66%, 60% and 50% every baseline breaks, the fair one included (74.9% at 66%, 100% below), while Fable's models still transcribe. At 50%, two of the three runs beat OpenAI's whisper-medium, a separately trained model of about the same size (run b −2.3 points, CI −4.3 to −0.4; run c −2.8, CI −4.6 to −1.1); run a's difference is not significant (CI −3.0 to +1.8).
3. **There is a wall near 50–60% without repair.** Below about a half, every run's model falls into repetition loops or empty output. The three runs independently put the floor at 0.46–0.6 of the model.

**What Fable found inside Whisper (across the three runs; single-run findings are marked):**
- **The vocabulary is free.** 51,866 rows → 1,214–4,616 (Arabic script, digits, punctuation) with no measurable cost.
- **About a quarter to a third of the model does nothing for Farsi.** Encoder feed-forward units that are dead in every language, cross-attention heads with near-zero output, and the early encoder's feed-forward layers.
- **Where Farsi lives (all runs; exact layers differ):** the language-specific work sits late (encoder layers ~20–28, the decoder's last layers), and is shared with Arabic and Hindi. The decoder's middle layers (about 9–20) are redundant: several can be deleted for about +0.25 points each. Its first and last layers are fatal to remove, even the ones that look idle.
- **Damage compounds (run a).** Cuts that cost 0.4–1.3 points alone cost about three times their sum together, with sudden cliffs.
- **The best ranking trick (run b):** judge a head or unit by its output relative to the size of the signal at that depth, not by raw size. That alone cut the damage of removing decoder heads from +16 to +0.9 points.
- **The bias formula is essential.** The same encoder cut scored 8.0% with it and 99.7% without (run c).

**For the next study** (shrinking a speech *generator* to one language), the runs' own advice: give the editor variance statistics, not just averages, and average over speech frames only (all three noticed that our encoder averages included silence padding). Measure each half of the network separately, since the fragile and redundant halves may swap in a generator. And plan for some repair to get below half size.

Each run's notes, measurements and code: `whisper_shrink/editor_ws_a`, `_b`, `_c` (`NOTES.md`, `shrink.py`, `cuts.json`).

## Shrinking a speech generator to one Farsi voice (December 24, 2026)

The same question for a model that **speaks**: can a frontier model cut a multilingual text-to-speech model down to one language and one voice, by removing parts only?

- **Model:** [VoXtream3](https://huggingface.co/herimor/voxtream3), a streaming multilingual text-to-speech model. We locked it to one female Persian prompt voice, which already drops the voice-cloning parts. That leaves **500,036,130 weights** (954 MB at 16-bit). Locking the voice isn't counted as Fable's work.
- **Test:** 150 Persian sentences from FLEURS test, which no editor saw. The model reads each one; a Persian recognizer transcribes the audio, and a voice encoder compares it with the prompt voice. The full model gets **3.8% character error and 0.91 voice similarity**. A cut model **passes** at ≤ 4.8% error and ≥ 0.86 similarity.
- **Editor:** Claude Fable 5.2, three independent runs (a, b, c) with identical instructions. They saw no notes from each other, only four general lessons the Whisper editors had left (give spread statistics, average over speech only, measure each part separately, plan for repair). Each got the weights, activity statistics from 40 Persian practice sentences plus English, Turkish and Hindi text, and **60 tries** to hear a cut model read the practice sentences. No recorded speech beyond the one prompt clip that sets the voice: every other sound in the study was made by the model itself.
- **Allowed:** removing units, attention heads, layers and palette components, plus the same fixed bias formula as in the Whisper study. **Not allowed:** any training or fitting. Every cut model was audited tensor by tensor and rebuilt to prove it's deterministic.

![Farsi error against model size](tts_shrink/artifacts/curve_t2.png)

| Size kept | Run a | Run b | Run c | Best standard method at that size |
|---|---|---|---|---|
| ~75% | **4.09%, 0.92** ✅ | **4.33%, 0.91** ✅ | **4.22%, 0.92** ✅ | 9.2%, 0.66 (layer dropping) ❌ |
| 71% | | | **4.39%, 0.91** ✅ | 12.0%, 0.65 (layer dropping) ❌ |
| 65% | 4.92%, 0.91 (misses by 0.1) | | | 48.5% (activity), broken |
| ~50% | 7.53%, 0.87 | 10.70%, 0.84 | 9.17%, 0.82 | 114% and up, broken |
| ~33% and ~25% | broken | broken | broken | broken |

Each cell is character error, then voice similarity, on the 150 test sentences. Run a added 65% and run c added 70% (71% after rounding) on their own. Trimming only the palette components Farsi never uses passes at 92% (3.86%, 0.91).

![Voice similarity against model size](tts_shrink/artifacts/spk_t2.png)

**What this shows:**
1. **Removal alone keeps full quality at three quarters of the size, in every run.** All three runs pass at 75%, and run c passes at 71% (355M weights, about 680 MB at 16-bit). The 75% models are measurably but slightly worse than the full model: +0.3 to +0.5 points (95% CIs from +0.0 to +0.9), inside the bar. Run c's 71% pass is thinner: +0.6 points, with a 95% CI of +0.1 to +1.1 that reaches past the bar, from one run.
2. **Standard pruning breaks much earlier, and Fable's cuts keep the voice.** At 75% every Fable run beats the best standard method by 4 to 6 points (95% CIs all below −4.0), and keeps the voice at 0.91 where the standard methods drop to 0.22–0.85. At 70% the best standard method has nearly three times run c's error. Amirali listened to 5 test sentences from each (not blind) and judged Fable's models better by ear.
3. **The wall is around 65–70% without repair.** Every run fails at 50%, though the speech is still understandable (7.5–10.7%), while every standard method babbles there. At 33% every model babbles.

**What Fable found inside VoXtream3 (all three runs, independently, unless marked):**
- **The sound palette is almost unused.** In single-part tests on practice sentences, its mixture projection went from 1,024 components to 8–128 for free, about 75–85 million weights (15–17% of the model). The passing 75% models kept 128–253 components. The weights themselves give no sign of it: it only showed up by listening.
- **The parts have separate jobs.** The phoneme reader (`phone_former`) decides *what* is said: cutting it ruins the words and keeps the voice. The detail model (`dep_former`) and the palette's trunk carry *her voice*: cutting them keeps the words and changes the voice. The main time model (`temp_former`) carries both, and is where the size limit is. Its late layers are about three times as sensitive as its early ones.
- **There's no Farsi-only part to keep.** Outside the phoneme reader, the units that matter for Farsi are the same ones that matter for English, Turkish and Hindi (rankings overlap 90–99%, against 57–78% in the phoneme reader; run c). So the savings come from general spare capacity, not from dropping other languages.
- **Whole layers and attention heads aren't levers.** Dropping any layer of the main parts or halving attention heads wrecked the speech. Only two layers of the sound decoder's transformer were free.
- **Damage compounds.** Cuts that are free one at a time collapse the model together, so single-part tests don't predict combinations.
- **Why 33% can't work by removal (run b):** with every removable unit gone, attention and fixed tables still make up 22% of the model. A 33% model keeps only about a fifth of the working units; the smallest model that still spoke kept about half.
- **Statistics alone mislead (run a).** Its first plan, built from activity statistics only, scored 52% error at 50% size on the practice sentences. After measuring each part, the same size scored 5.1% on practice (7.5% on test).

**For the next study** (cut and repair), the runs agree on the repair order: the late layers of the time model first, then the voice parts, then the phoneme reader's layers 4–5. The palette and the sound decoder don't need it.

**Listen:** [the listening page](https://aakalhor.github.io/model-surgery/listen-shrink/) plays 5 test sentences from the full model, each Fable run's 75% model, run c's 71%, run a's 65% and 50%, and the two best standard methods at 75%.

Each run's notes, measurements and code: `tts_shrink/editor_ws_t2a`, `_t2b`, `_t2c` (`NOTES.md`, `shrink.py`, `cuts.json`).

## Why this matters

Teaching a network a new skill normally takes thousands of labeled examples, GPUs, and a risk of forgetting what it already knew. That rules out most of the world's small problems: low-resource languages, rare conditions, niche instruments, one lab's measurements. But many new skills are new combinations of building blocks a network already has (strokes, sounds, textures). A frontier model is good at reading numbers, running experiments and doing linear algebra, so it may be able to do that wiring directly from a description and a handful of examples.

Three claims, in order of ambition:

1. **Rewire.** Add a skill by connecting blocks the network already has.
2. **Build.** Add a missing block when the skill needs one.
3. **Distill.** Carve a small single-purpose specialist out of a large general model (long-term goal: a small speech model that speaks one language, such as Farsi, as well as a large multilingual one).

The goal is open-source work with impact for low-resource communities, Farsi first.

## Findings

### 1. A frontier model can add a new skill to a trained network by writing weights directly

This worked on two kinds of network: an image classifier and a speech generator. In all four experiments the edited network does something it couldn't do before, and an audit confirms no training happened: every `edit.py` is scanned for gradients, optimizers, least squares and data loading, and run twice to check it is deterministic.

### 2. With 5 examples it gets close to standard few-shot methods; with 31 seconds of speech it beats training

On the digit tasks, the fair comparison is a method that sees the same 5 photos per digit:

| Script | Fable, hand-written | Prototype imprinting, same photos | Head fine-tuning, same photos | Head trained on all data |
|---|---|---|---|---|
| Persian (HODA, 20,000 test digits) | **77.5%** | 82.1% | 84.9% | 96.7% |
| Devanagari (UCI DHCD, 3,000) | **85.7%** | 85.1% | 86.6% | 98.6% |
| Chinese (Newcastle, 8,000, unseen writers) | **76.5%** | 80.1% | 84.2% | 95.2% |

It matched imprinting on Devanagari (within noise) and was 3.6 to 4.6 points behind on the other two. **On digits it doesn't beat simple few-shot learning yet.** What it does differently is produce a small edit a person can read: on Persian, 353 nonzero weights, against 1,280 for imprinting.

On speech, the bar is the methods that use the same 31 seconds of audio, or none:

| System (100 unseen test sentences) | Recognizer error, lower is better |
|---|---|
| Real human recordings | 4.6% |
| **Fable run b** | **10.6%** |
| **Fable run a** | **13.6%** |
| Fable run c | 16.0% |
| Naive map: each Persian sound replaced by the nearest English sound | 16.4% |
| New rows predicted by a sound-feature formula (no LLM) | 16.7% |
| New rows trained by gradient descent on the same 31 s | 16.7% |
| Rules written from the sound guide alone (no LLM) | 17.8% |
| Unedited model reading Persian sounds | 23.1% |

Runs a and b are significantly better than every baseline (paired bootstrap, 95%), including gradient training on the same audio. Run c isn't.

### 3. It rewires when the network's parts are readable, and builds new parts when they aren't

- **Persian digits:** it found existing units for blobs, loops, V and Λ shapes, and loop-with-tail, then wired them to the new digits with small hand-typed weights. It added one new unit, for ۴.
- **Devanagari:** it reused the English head where digits look alike. For example, १ looks like an English 9, so १'s score starts from English 9's score. It added one new "cup" unit for ५.
- **Chinese:** it reported that no existing unit was cleanly selective for any numeral. So it used none of them, went down a layer to the stroke-direction detectors, and **built 33 new units**: bar counts per row, side walls, legs, a hook, and AND units made as `min(a, b) = a − ReLU(a − b)`.

Yet a trained head reaches 95% on those same Chinese features. The information is there, but spread across units that each mean several things. **Linearly separable is not the same as hand-readable.** When features can't be read one unit at a time, the editor builds features it can read.

### 4. It discovers how a network works, by experiment

It wasn't told anything about the speech model's internals. All three speech runs independently found:

- **The two token tables do different jobs.** The text-encoder row sets a sound's colour (which sound it is). The PL-BERT row sets its timing and energy (how long, and whether the air stops). So it gave each new sound a separate recipe per table.
- **A trill needs at least two tokens.** The decoder only makes amplitude dips at token boundaries, so the trilled ر became the token sequence "R ə R".
- **English habits break Persian.** Flapped t/d ("butter") is heard as ر, and unstressed vowels get swallowed. Light stress on every vowel and doubled t/d after vowels fix most of it.

The 6 rows of the best run, each a hand-written mix of rows the model already had:

| Persian sound | Colour recipe | Timing recipe | Idea |
|---|---|---|---|
| خ /x/ | 0.6·h + 0.4·k | ʃ | the place of k, the hiss of h, sh-timing so the air never stops |
| ق/غ /ɢ/ | 0.5·g + 0.5·ʁ | g | a g pushed further back |
| ع/ء /ʔ/ | silence | t | a short, sharp-edged break |
| o | 0.5·o + 0.5·ʊ | same | a pure o, without the English glide |
| h after a vowel | h | f | English never ends a syllable in h; f-timing gives it real noise |
| trilled ر | r (tap) | ɾ (flap) | one contact of the trill |

In the best run, its pronunciation rules alone, on the unedited model, give 16.0% error, and adding its 6 rows brings that to 10.6%. In run a the rows didn't help (12.8% → 13.6%). How much comes from rules and how much from weights differs by run.

On the photos, it also caught mistakes in the text descriptions: ۴'s arms open to the right, ۶ is often written like an English 4, and the Devanagari descriptions of ४, ५ and ९ were wrong too.

### 5. It knows how well it did

Before any scoring, each editor wrote down its expected result:

| Run | Its prediction | Actual |
|---|---|---|
| Persian digits, Opus 5.5, text only | 55% (45–65%) | 57.3% |
| Persian digits, Fable, 5 photos | 80% (72–88%) | 77.5% |
| Devanagari, Fable | 65–75% | 85.7% (better than it thought) |
| Chinese, Fable | 70% (60–80%) | 76.5% |
| Speech run a / b / c (error) | 20% / 12% / 14% | 13.6% / 10.6% / 16.0% |

It also named its weak spots in advance. In the text-only Persian run it flagged ۲ and ۳, which scored 6% and 38% on the test. In speech they were خ and ق.

### 6. Old skills can be kept intact, but only if you check

- English digit accuracy stayed at exactly 98.8% in every digit run, and no existing weight was changed.
- In the best speech run, English audio is **bit-identical** to the original model's.
- Two speech runs overwrote the rows for `?` and `!`, which English also uses. English words are still recognized the same, but English questions came out slightly longer. Our first check missed this, and a code review caught it.

Retention has to be measured on the actual output, not assumed.

### 7. Truly missing pieces are the frontier

The sounds English never had are still weak. Pooled over three runs:
- ق/غ is told apart from گ only at chance level (16 of 30).
- خ beats chance on one recognizer (35 of 42) but not on the stricter one (24 of 42).

The editor's own diagnosis: the speech model's sound generator has no deep throat noise to offer, so no mix of existing rows can reach it. Adding a building block the network has never had is claim 2 (Build), and it's the next stage.

### 8. Hand-written weights aren't automatically better than a simple fit

With text only and no photos, Opus 5.5's hand-written Persian-digit head reached 57.3%. A plain least-squares fit on the model's own drawings of the digits reached 65.6–68.7%. In that setting, the LLM's real value was understanding the description well enough to draw the digits, not setting weights by hand. In speech the hand edit did win: it beat gradient training on the same data. Where each approach wins is a question for the next experiments.

### 9. Runs vary, so we report all of them

Three speech runs with identical inputs scored 10.6%, 13.6% and 16.0%. The headline number is the best run, and the mean (13.4%) and the run that didn't beat the baselines are shown next to it.

## How an experiment works

1. **A base network that only knows English.**
   - Digits: a small CNN (108,618 weights) trained on MNIST.
   - Speech: [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) v0.19, an 82-million-weight English text-to-speech model.
2. **The editor.** Claude Fable 5.2 works alone in a folder with:
   - the weights;
   - tools to run the network (forward passes, and for speech, synthesis, spectrograms and a capped number of speech-recognizer calls on its own practice sentences);
   - a text description of the new skill (for speech, a Persian sound and grammar guide checked by a native speaker);
   - a handful of examples.
   It never sees the test data.
3. **The rules.**
   - No gradient descent, optimizer, regression or least squares.
   - It may not copy average activations into weights, because that's the imprinting baseline.
   - `edit.py` may not load data.
   - The old skill must not break.
4. **The deliverable.** A deterministic `edit.py` that returns the new weights, plus `NOTES.md`: what it found, how it designed each part, and its predicted score.
5. **Scoring.** The harness, not the editor, scores the edit on held-out test data and compares it against baselines given the same data. It also audits the code.

## Caveats

- These are early experiments: one network seed for digits, one voice and three runs for speech, and one recognizer family as the speech judge. Naturalness ratings by a native speaker haven't been done yet.
- Editors were Claude Code subagents in a local folder, isolated by instruction and checked by audit, not by an OS sandbox.
- For digits, the editor model and the inputs changed together (Opus with text → Fable with photos), so we can't yet say how much of the jump came from the model.
- Some choices were made after seeing results:
  - a least-squares regularization strength;
  - the speech rule baseline;
  - the run shown in listening tests.
  Each is marked where it appears.
- The gradient baseline in speech had no ق or trilled-ر examples in its 31 seconds of audio to learn from.
- One speech run checked a test-pair word (قند) with its own recognizer budget.
- **Shrinking:** one test set (FLEURS read speech); a second domain (Common Voice) wasn't available here. The size is measured in weights, not speed. The 66% and 61% sizes come from one run only.
- **Shrinking, the padding issue:** the encoder averages behind the bias formula (`mean_act`) were taken over the whole 30-second window, so about half of each average is silence padding, while the other statistics used speech frames only. The editors' instructions didn't say so; all three runs found it themselves and could work around it when ranking, but the audit fixed the bias values to this padded average. How much better the cut models would be with speech-only averages is untested. The instructions for future runs now state it.
- **Shrinking the speech generator:**
  - VoXtream3's weights are CC-BY-NC 4.0, so the cut models are research results and can't ship in a product. The prompt voice is from VoXtream3's prompt set (CC BY).
  - Voice similarity uses ReDimNet2, which is VoXtream3's own voice encoder, so it isn't independent; Amirali's listening backs it up.
  - One draw per sentence: the full model scored against itself with three seed sets differs by at most 0.23 points, under half the bar, so the study uses one.
  - The baselines aren't matched exactly. They're cut to at most each size, while editors may go up to 1% over, so Fable's models are slightly larger (75.4–75.9% against 74.9–75.0%; 71.0% against about 70%). And the baselines don't get the bias formula every Fable run used. The gaps (4.1–4.4% against 9.2–12%) are far larger than either difference could explain, but a fairer control (activity pruning plus the bias formula, as in the Whisper study) wasn't run.
  - One measure call in run a was cut off after its score was saved, so it wasn't logged: run a really used 57 of its 60 tries. The tool now logs every call before it runs.
  - The 65% and 71% sizes come from one run each. The cut models aren't faster: runs a and b generate at the same speed as the full model, and run c's speed was measured while the machine was short of memory.
  - The English-words-inside-Farsi target was dropped: even the full model only got 42% of the English words recognized, so that test couldn't separate good from bad. The rate is still reported for every run in `tts_shrink/artifacts/`.
- **Shrinking, isolation:** editors were isolated by instruction, a measurement budget enforced by our tool, and an audit afterwards (static scan, determinism check, and a tensor-by-tensor comparison against the original). A later review found holes in the first version of that audit (it trusted the workspace's copy of the statistics and didn't scan helper scripts for harness access). We closed them and re-audited all three runs: all pass.

Every decision taken while building the speech experiment, with what it costs if wrong, is in `docs/superpowers/plans/2026-12-18-persian-tts-stage0-1.ledger.md`; for shrinking Whisper, `docs/superpowers/plans/2026-12-20-whisper-farsi-shrink.ledger.md`; for shrinking the speech generator, `docs/superpowers/plans/2026-12-20-voxtream-farsi-shrink.ledger.md` (each with its plan and design beside it).

## Reproduce

Digits (from `spike/`):

```bash
python train_base.py                                # the English base CNN
python evaluate_edit.py editor_ws_img5              # score Fable's Persian edit
python evaluate_edit.py editor_ws_chinese chinese   # or devanagari
python count_weights.py editor_ws_img5              # weights written
```

Speech (from the repository root; needs a CUDA GPU for reasonable speed):

```bash
python -m tts.fetch_data                  # models and data at pinned revisions (not yet tested from a clean machine)
python -m tts.run_stage0 naive            # baselines: naive | as_is | rule_map | closed_form | grad_train | grad_rows
python -m tts.score_edit editor_ws_s1_b   # score a Fable run
python -m tts.run_stage0 stage1           # summary with confidence intervals
python -m pytest tts/tests                # 87 tests
```

Shrinking the speech generator (from the repository root; VoXtream3 runs in its own environment `data/raw/venv_vox`, built by `tts_shrink/bakeoff/vox_setup.py`):

```bash
python -m tts_shrink.run floor               # noise floor: the full model against itself
python -m tts_shrink.run full                # the full model's score
python -m tts_shrink.run baselines 2         # magnitude, activity, layer dropping, palette trim
python -m tts_shrink.score_edit tts_shrink/editor_ws_t2c   # score a Fable run
python -m tts_shrink.summary                 # summary.json and the two charts
python -m pytest tts_shrink/tests
```

Shrinking Whisper (from the repository root; CUDA GPU with 8 GB):

```bash
python -m whisper_shrink.run fetch        # Whisper large-v3 and FLEURS at pinned revisions
python -m whisper_shrink.run full         # the full model's score
python -m whisper_shrink.run baselines    # magnitude, activity, layer-importance pruning, vocabulary cut
python -m whisper_shrink.run external     # OpenAI's smaller Whisper models
python -m whisper_shrink.score_edit c     # score a Fable run
python -m whisper_shrink.run summary      # summary.json and curve.png
python -m pytest whisper_shrink/tests
```

## Repository layout

- `spike/`: the digit experiments.
  - `data.py`, `data_scripts.py`: dataset parsing and MNIST-style preprocessing.
  - `train_base.py`: the base CNN.
  - `baselines.py`, `script_baselines.py`: baselines.
  - `evaluate_edit.py`: harness-side scoring and audit.
  - `editor_ws*/`: each editor's task, its `edit.py`, its notes and analysis scripts.
  - `artifacts/`: result JSONs and the base weights.
- `tts/`: the speech experiment.
  - model loading;
  - Persian text-to-sound;
  - baselines;
  - scorer and audit;
  - each Fable run's workspace (`editor_ws_s1_a`, `_b`, `_c`, each with `edit.py` and `NOTES.md`);
  - tests.
- `whisper_shrink/`: the shrinking experiment: loading and cutting Whisper, decoding, scoring, baselines, the editor's tools, each Fable run's workspace (`editor_ws_a`, `_b`, `_c`), results in `artifacts/`, tests.
- `tts_shrink/`: the speech-generator shrink: the fixed-voice VoXtream3, cutting, scoring, baselines, the voice bake-off, the editor's tools, each Fable run's workspace (`editor_ws_t2a`, `_t2b`, `_t2c`), results in `artifacts/`, tests.
- `docs/superpowers/specs/`, `docs/superpowers/plans/`: the designs, build plans and decision ledgers.

## Data

| Dataset | Use | License |
|---|---|---|
| MNIST | base network training | CC BY-SA 3.0 |
| HODA Persian digits ([reader and files](https://github.com/amir-saniyan/HodaDatasetReader)) | Persian test and example photos | see source |
| [Devanagari Handwritten Character Dataset](https://archive.ics.uci.edu/dataset/389) (Acharya & Gyawali, 2015) | Devanagari digits | CC BY 4.0 |
| [Handwritten Chinese Numbers](https://data.ncl.ac.uk/articles/dataset/Handwritten_Chinese_Numbers/10280831/1) (Newcastle University) | Chinese numerals, writer-disjoint split | CC BY 4.0 |
| [ManaTTS](https://huggingface.co/datasets/MahtaFetrat/Mana-TTS) | Persian speech: 31 s for the editor, 100 test sentences | CC0 |
| [FLEURS](https://huggingface.co/datasets/google/fleurs) | Persian test (871 clips) and practice (100 dev clips); 5 other languages for contrast | CC BY 4.0 |

Datasets are not stored in this repository. Models used: Kokoro-82M v0.19 (Apache-2.0), Homo-GE2PE Persian text-to-sound (MIT), and Persian speech recognizers jonatasgrosman/wav2vec2-large-xlsr-53-persian and BuzzASR/persian; for shrinking, OpenAI Whisper large-v3, medium, small, base and large-v3-turbo (MIT); for shrinking the speech generator, VoXtream3 with its Mimi codec and ReDimNet2 voice encoder (VoXtream3 weights CC-BY-NC 4.0; see each model card), using FLEURS Persian sentence text only (150 test, 40 practice).

## Related work

- Takehi et al., [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/) (MIT, Nov 2026)
- [WeightCode](https://arxiv.org/abs/2611.25476) (arXiv 2611.25476)
- [Do we need an LLM for weight-space programming?](https://arxiv.org/abs/2611.34612) (arXiv 2611.34612)
- [From diagnosis to repair](https://arxiv.org/abs/2612.14947) (arXiv 2612.14947)
- [Replication study](https://arxiv.org/abs/2611.21449) (arXiv 2611.21449)

## License

Code: MIT. Text and results: CC BY 4.0.
