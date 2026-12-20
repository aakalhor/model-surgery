# Whisper large-v3 -> Farsi only, by removal alone: notes

Full model: 1,543.5M parameters, practice CER 6.6% (6.55% measured with the vocabulary cut only).
Bar for "as good as the full model": CER <= full + 1.0.

## Result in one table

| target | params kept | practice CER (measured) | predicted test CER | inside the +1.0 bar? |
|---|---|---|---|---|
| 0.75 | 0.7541 (1164.0M) | 6.67% | about 6.9% (6.5-7.6), i.e. full-model test CER + 0.1 to 0.5 | yes |
| 0.50 | 0.5052 (779.7M) | 10.02% | about 11% (9-14), i.e. full + 3 to 7 | no |
| 0.33 | 0.3359 (518.4M) | 159.6% | broken, > 100% (repetition loops) | no |
| 0.25 | 0.2541 (392.3M) | 96.6% | broken, about 100% (mostly empty or wrong output) | no |

The test predictions assume the full model's test CER is close to its practice CER (6.6%); if it is not,
shift the 0.75 and 0.50 predictions by the same amount. No extra fraction is offered: nothing below 0.25
works. The smallest size I measured inside the bar is 0.754; 0.666 gave 7.81% (0.26 points outside it).

Measured frontier (all with the same recipe, practice clips):
0.958 -> 6.55, 0.754 -> 6.67, 0.741 -> 6.68, 0.666 -> 7.81, 0.651 -> 8.77, 0.618 -> 9.57,
0.505-0.510 -> 9.4 / 10.0 / 10.2 / 10.9 / 11.2 / 12.5 (six neighbouring configurations), 0.336 -> 160 / 174 / 199, 0.254 -> 97.

Two cautions about these numbers:
- Below about 0.65 the CER is driven by a few clips that fall into repetition loops, not by a uniform
  loss of accuracy (the ten printed sample clips of the 0.5 model average about 7% CER while the set
  average is 10-12%). A change of one head in a hundred moved the 0.5 CER between 9.4 and 11.2. So the 0.5
  number carries roughly +-2 points of noise on practice, and the test set will have its own tail.
- The 0.5 configuration is the best of six close variants on the practice clips, so its 10.0% is a little
  optimistic; the six average 10.7%. That is why the test prediction is 11%.

Measure calls used: 52 of 60.

## What is removed (the recipe; knobs are in configs.json, the script is make_cuts.py)

Every decision is a ranking of parts by a cost computed from stats/ and the weights, plus one knob per
family (what fraction to keep) that was set by measuring CER.

1. Vocabulary: keep 1,214 of 51,866 rows: every byte-level token that can occur in Arabic-script text
   (bytes of U+0600-U+06FF, ZWNJ/ZWJ, space), tokens made only of digits and basic punctuation, the tokens
   the full model emitted on the practice clips, and ten special ids (50256-50258, <|fa|> 50300,
   50359-50364). Costs nothing (6.55% vs 6.6%) and removes 64.8M (4.2%).
2. Decoder cross-attention heads, ranked by mean output norm on Farsi over all layers together. Half of them
   (320 of 640) can go at zero cost (6.55%). Nearly all cross heads of decoder layers 0-9 are idle; the
   surviving ones sit in layers 20-31 plus one or two strong heads in layers 6, 7, 10, 12, 13, 16 (these look
   like the alignment heads). Keeping only 20% costs +3.8.
3. Feed-forward units, with the ffn_mean compensation. Unit cost = (estimated std of the unit's output on
   Farsi) x (norm of its fc2 column) / (estimated residual-stream norm at that layer). The std is estimated
   from mean_act and fire_rate under a Gaussian pre-activation model (gauss.py, gscore.py).
   - Encoder: a third of the units are dead on every language (mean |output| < 0.003; layers 1-11 are 60-85% dead,
     with small fc2 columns, apparently weight-decayed away). Keeping 50-60% of encoder units costs 0 to +0.4.
     Going to 30% is a cliff (37% CER).
   - Decoder: only layers 0-5 have many dead units. Later layers use a dense code: nearly every unit sits in
     the negative lobe of GELU (fires 1-5% of the time) and carries a small share of the signal. Keeping 90%
     is free, 60% costs +0.4, and keeping 20% destroys the model.
4. Decoder self-attention heads, ranked by output norm / stream norm. Keeping 50% costs +0.9. Ranked by raw
   output norm it costs +16, because the early decoder layers write small vectors into a small stream
   (token embeddings have norm about 0.75) and a raw-norm ranking deletes them first.
5. Encoder self-attention heads, same ranking: keeping 80% is free, 75% with 50% of the units +0.8, 50% +2.7.
6. Whole decoder layers 11, 17, 18, 20 (lowest estimated relative write): +0.45 for 105M. Ten spaced middle
   layers cost +1.9 alone but do not combine with thinning (33% CER); a contiguous block (10-23) or the early
   layers (1-5) give > 100% CER. Encoder layers: four spaced ones cost +0.1 alone, but together with unit
   pruning and a 10% head cut +5.6, and eight give 35-45% CER; so no encoder layer is dropped in the delivered models.

Per fraction (kept fractions; he/hs/hc = encoder-self / decoder-self / decoder-cross heads):

| target | encoder units | he | decoder units | hs | hc | decoder layers dropped |
|---|---|---|---|---|---|---|
| 0.75 | 0.60 | 1.0 | 0.90 | 1.0 | 0.50 | none |
| 0.50 | 0.50 | 0.70 | 0.60 | 0.65 | 0.40 | 11, 17, 18, 20 |
| 0.33 | 0.42 | 0.55 | 0.26 | 0.36 | 0.30 | 11, 17, 18, 20 |
| 0.25 | 0.33 | 0.41 | 0.18 | 0.29 | 0.21 | 11, 17, 18, 20 |

The 0.33 and 0.25 entries are the same recipe pushed to the size limit so that shrink() returns a model of
the right size; they do not work. Single-side probes show why: the encoder alone stops working near 320M
(of 637M: 9.1% CER at 323M, 71% at 262M) and the decoder alone near 390M (of 906M: +1.9 at 406M, +3.2 at
388M, +7 to +8 at 342M, 93% at 250M), and the two losses multiply when combined (+0.8 and +1.9 alone gave +6
together). Their sum, about 0.46 of the model, is the floor of this method.

## Where Farsi lives

- Vocabulary: 198 distinct tokens on the practice clips; 597 tokens can spell Arabic script at all. Farsi is
  written almost character by character.
- Encoder layers 0-19 are language-agnostic (unit firing rates correlate 0.94-1.00 between Farsi and Arabic
  or English; fewer than 30 Farsi-specific units per layer). Layers 20-28 are language-specific (correlation
  with English drops to 0.67-0.86; 60-140 Farsi-specific units per layer). Head output norms are the same for
  all six languages (correlation 0.97-0.98).
- Decoder layers 0-5 are shared. From layer 6 on units split by language, most in layers 12-23 (correlation
  with English 0.37-0.6), and layers 28-30 hold 260-400 units each that fire on Farsi at more than 3x the
  rate of the other languages. Farsi's decoder activity is nearly the same as Arabic's and Hindi's
  (0.9-0.98) and far from English, Turkish and Mandarin, for heads as well (0.96-0.98 vs 0.73-0.86).
- None of this made Farsi separable: the Farsi-relevant units are not a small set, and removing the units
  that only other languages use is exactly the cheap 25-35% that the 0.75 model takes.

## What did not work

- Ranking units by a variance bound that treats never-firing units as constant (first two calls): keeping
  20% of units gave 68-84% CER. The never-firing units carry the signal in aggregate.
- Raw (not stream-relative) rankings in the decoder: +16 instead of +0.9 for self heads, +1.7 instead of
  +0.4 for units.
- "Soft" layer removal (empty layer that keeps its FFN mean through ffn_mean): slightly better than a hard
  drop (34 vs 45, 186 vs 218) but no rescue.
- Keeping decoder self heads and cutting units and cross heads harder instead (same size): no better.

## Lessons for the text-to-speech study

1. Measure the cheap removals first and one family at a time; the first call here combined two untested
   cuts and told me nothing. Budget one call per family at a moderate level before any combination.
2. Rank by write relative to the residual stream at that depth, not by raw norm. It was the largest single
   improvement (a factor 10 in damage). A TTS decoder starts from small embeddings in the same way.
3. Expect about a quarter of the model to be free (dead units, idle cross heads, the vocabulary), and a
   steep wall after that. The mean-only compensation cannot repair a dense code; if any second-moment
   statistic is allowed in the next study (per-unit variance, or the mean taken on real frames only), ask
   for it: the encoder statistics here are averaged over the padded 30 s window, so they describe padding
   more than speech, and the unit scores for the encoder are weak because of it.
4. Losses in the encoder and the decoder multiply. Calibrate the two sides separately, then spend most of
   the remaining calls on combinations, since single-family numbers overstate what a combination can take.
5. Layer removal: spaced single layers in the middle are cheap, contiguous blocks and the first layers are
   fatal, and layer removal does not combine with thinning of the neighbours.
6. For a generator the failure mode will matter more than the mean. Here the shrunken recognizer fails by
   looping on a few clips; a TTS model will fail by babbling or not stopping. Ask for the per-clip
   distribution (or a stop/length statistic), not only an average; ten sample clips hid the tail.
7. The language-specific parts are late (encoder 20-28, decoder 12-30) and shared with related languages
   (Arabic, Hindi). For TTS the input and output sides swap, so expect the language-specific part near the
   text encoder's top and the shared acoustic part in the generator, and expect the vocabulary cut on the
   text side to be free.

## Files

- shrink.py, cuts.json (10 MB: kept indices and ffn_mean vectors per fraction), configs.json (the knobs).
- make_cuts.py -> build.py (rankings and cut assembly) -> lib.py (scores, vocabulary, ffn_mean, parameter count).
- gauss.py, gscore.py (unit std estimate -> gstd.npz), stream.py (stream-norm estimate -> stream.npz),
  w2norms.npz (fc2 column norms).
- an_heads.py, an_vocab.py, an_farsi.py, energy.py: analysis. exp/: every measured cuts file and its log;
  exp/final_*.log are the shrink.py runs.
