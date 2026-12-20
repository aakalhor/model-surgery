# NOTES: Whisper large-v3 cut down to Farsi by removal only

## Result

Only the 0.75 size keeps the full model's accuracy. 0.50 still transcribes but is about 5 points worse;
0.33 and 0.25 do not work.

| target | kept fraction | params | practice CER (measured, via shrink.py) | practice WER | predicted test CER |
|---|---|---|---|---|---|
| full model | 1.000 | 1,543,490,560 | 6.6 (given) | about 21.7 | T (unknown to me) |
| 0.75 | 0.7561 | 1,167,044,624 | **6.52** | 20.97 | T + 0.4 (range T - 0.1 to T + 1.0); about 7.0 if T is 6.6 |
| 0.50 | 0.5029 | 776,225,780 | **11.50** | 34.72 | about 13 (range 11 to 16) |
| 0.33 | 0.3341 | 515,664,161 | **92.59** | 100.64 | about 95 (range 85 to 110): broken |
| 0.25 | 0.2376 | 366,677,986 | **100.00** | 100.00 | 100: broken, emits punctuation or nothing |

`EXTRA_FRACTIONS` is empty: nothing below 0.25 can work when 0.33 already fails.

How sure the predictions are:
- 0.75: the 6.52 is partly luck. Four sibling plans at 0.738-0.750 measured 6.70, 6.96, 6.98 and 7.35, so the
  run-to-run spread from small plan changes is about 0.3. I expect +0.4 over the full model on test, and it
  is likely but not certain to stay inside the +1.0 bar.
- 0.50: six plans at 0.49-0.51 measured 10.95 to 13.36. The level is a plateau, not a tuning accident, and a
  few clips with repetition loops move the number by a point. I added 1.5 for unseen audio because the plan
  sits close to two cliffs (see below).
- 0.33 / 0.25: the models are past the collapse point; the exact number depends on which garbage they loop on.

Measure calls used: **48 of 60**. Call 1 (vocabulary cut only) ran, but I piped it through `tail` and lost
the CER line, so I have no direct number for "vocabulary cut alone"; the sample transcripts looked like the
full model, and call 11 (vocabulary + encoder cut) measured 6.59.

## What is in each plan (`cuts_specs.json` has the exact recipe, `cuts.json` the indices)

Common to all: vocabulary 51866 -> 4616 rows (2769 for the two smallest plans).

- **0.75** (`c75g`): encoder FFN layers 0-19 keep the units holding 98% of the activity score; decoder FFN
  layers 0-5 and 25-31 lose only units that are silent on Farsi, layers 6-24 keep 3584 of 5120 units;
  152 cross-attention heads whose output is under 1% of the residual stream are removed. No other head, no
  layer.
- **0.50** (`x4`): the above, plus decoder FFN at 1536 / 768 / 3840 units (layers 0-5 / 6-24 / 25-31);
  decoder layers 9, 11, 17, 18, 20, 23 emptied (no heads, FFN replaced by its mean); in decoder layers 0-24,
  cross heads under 2% and self heads under 2.5% of the residual removed; 171 encoder heads removed (per
  layer, the weakest heads holding 5% of the squared output norm). Decoder layers 25-31 keep all heads.
- **0.33** (`y4n`) and **0.25** (`q1n`): the same families pushed further, plus 4 (8) emptied encoder layers.
  They are the least bad of the things I tried, not working recognizers.

All FFN removals carry the `ffn_mean` vector, computed with the same arithmetic as `tools/activity.py comp`
(checked equal on four layers). No other compensation, no rescaling, no hand-set values.

## Where Farsi lives, and what could be removed

**Vocabulary.** Only 348 tokens of the 50257 are Arabic-script; the full model emitted 198 distinct tokens on
the practice clips, all covered. I kept Arabic-script tokens, the 256 byte tokens, digits, punctuation, Latin
tokens of one or two letters (so a foreign name can still be spelled) and all 1609 special tokens. This frees
60 M parameters (3.9%) at no measured cost. For 0.33 and 0.25 I also dropped every token containing a Latin
letter, because those broken decoders loop on "z"; that moved 0.33 from 95.1 to 92.6.

**Encoder feed-forward, layers 1-12: mostly silent on Farsi, free to remove.** In layers 2-11, 60-75% of the
units have mean |output| below 0.001 on Farsi. Keeping the units that hold 98% of the score in layers 1-12
removes 121 M parameters and measured 6.59 (no change).

**Encoder feed-forward, layers 20-31: dense, not removable.** No silent units there; every unit sits at a
small negative value. Keeping 60% of the units in layers 20-31 cost +3.3 points for 63 M. Going from the 98%
rule to a 95% rule on layers 0-19 cost 3.5 points for 15 M inside the 0.5 plan.

**A trap in the encoder statistics.** In `stats/`, the encoder `mean_act` is not averaged over the same frames
as `mean_abs` and `fire_rate` (hundreds of units have |mean_act| > mean_abs, which is impossible otherwise;
decoder stats are consistent). My reading: `mean_act` covers all 1500 frames, mostly padding, while the other
two cover speech. Encoder layer 20 has 42 units that are large on padding and near zero on speech. Ranking by
`mean_abs` alone dropped them, the `ffn_mean` constant then put a 23-norm vector onto speech frames, and the
model output nothing (CER 100%). The fix was to add the gap |mean_act - speech-level estimate| to the score.
I did not verify the padding explanation directly; it is inferred from the numbers.

**Encoder heads and layers: expensive.** Removing the weakest heads holding 10% of squared output norm
(266 heads, 87 M) cost +0.8 alone; one step further (15%) inside the 0.5 plan gave CER 79%. Emptying four
middle encoder layers cost +2.0 for 79 M; emptying eight gave empty output.

**Decoder, three zones.**
- Layers 0-5: small in norm but essential. Hard-dropping layers 1-4 gave CER 170%. The residual stream
  entering the decoder has norm about 0.75, so a head with output norm 0.2 there is large; an absolute
  threshold on head norm destroyed these layers (CER 16.8%), a threshold relative to an estimated
  residual norm did not (7.4%).
- Layers 6-24: the redundant part. Keeping 15% of FFN units there (ranked by mean positive output) cost
  +0.85 for 212 M; emptying 4 layers cost +0.4, 8 layers +1.1, 12 layers collapsed (162%). The 12-layer set
  included layers 16, 19, 21, 24, each of which has one cross-attention head far stronger than the rest;
  I believe these are the audio-alignment heads, which I recall from memory and did not verify.
- Layers 25-31: FFN firing rate in layers 26-29 is 1.3 to 1.7 times higher on Farsi, Arabic and Hindi than on
  English, Turkish or Mandarin, so this is where script-specific output is shaped. Restoring this zone alone in the first
  0.5 plan took CER from 18.3 to 10.0. Mild FFN cuts (3840 of 5120) were free; head cuts cost +2.1 for 33 M.
- Cross-attention: most heads are negligible. Layers 0-5 sum to under 1.5 in output norm; in mid layers one
  or two heads carry 90% of the squared norm. 152 heads under 1% of the residual were free to remove.

**Costs compound.** Cuts that cost 0.4 to 1.3 points each alone gave 18.3% together at 0.5 (11.7 points, not
the 4 their sum suggests). The size curve is steep: 0.756 -> 6.5, 0.607 -> 8.2, 0.503 -> 11.5,
0.367 -> 64.8, 0.334 -> 92.6.

## Why 0.33 and 0.25 fail

At 0.26 the whole budget is 401 M. The encoder after every free cut is still 466 M, and each further encoder
cut is costly with a cliff right behind it; the decoder collapses below roughly 300 M. Five different
allocations at 0.33 measured 92.6 to 109.7. I do not think another allocation of the same removal families
fixes this; it needs retraining or a compensation richer than a per-layer constant.

## All measurements

Every row includes the vocabulary cut. "solo" means nothing else was changed.

| call | plan | fraction | CER | note |
|---|---|---|---|---|
| 1 | vocabulary only | 0.961 | lost | output truncated by my command |
| 2 | encoder FFN 25%, score = mean_abs x fire | 0.757 | 100.0 | empty output; padding-unit trap |
| 3 | same, gap-aware score | 0.757 | 67.4 | still far too much for the dense late layers |
| 4 | cross heads, absolute norm >= 0.2 | 0.862 | 9.64 | 464 heads |
| 5 | decoder self heads, absolute norm >= 0.15 | 0.906 | 16.82 | 258 heads, guts layers 1-3 |
| 6 | decoder FFN, 70% score mass per layer | 0.821 | 9.46 | |
| 7 | hard-drop decoder layers 1-4 | 0.893 | 170.1 | |
| 8 | decoder FFN layers 6-24 keep 768 | 0.824 | 7.45 | |
| 9 | cross heads >= 3% of residual | 0.870 | 7.95 | 427 heads |
| 10 | decoder self heads >= 3% of residual | 0.895 | 7.42 | 311 heads |
| 11 | encoder FFN layers 1-12, 98% mass | 0.882 | 6.59 | free |
| 12 | encoder heads, 90% norm mass | 0.904 | 7.38 | 266 heads |
| 13 | hard-drop decoder 11, 17, 18, 20 | 0.893 | 7.01 | |
| 14 | empty 8 mid decoder layers | 0.825 | 7.73 | |
| 15 | empty encoder 12, 14, 16, 17 | 0.910 | 8.63 | |
| 16 | c75a | 0.738 | 6.98 | |
| 17 | c50a (first 0.5 plan) | 0.505 | 18.29 | |
| 18 | empty 12 mid decoder layers | 0.757 | 162.6 | |
| 19-22 | c50a with one zone restored: encoder / dec 0-5 / dec 25-31 / dec 6-24 | 0.515 / 0.530 / 0.551 / 0.659 | 14.76 / 17.22 / 9.98 / 8.77 | |
| 23 | c50c, mid decoder cut very hard | 0.506 | 191.0 | |
| 24 | x1 | 0.504 | 12.58 | |
| 25-29, 31 | x1 plus one extra cut: late heads / encoder heads 85% / 2 more emptied layers / early harder / mid heads harder / late FFN 3840 | 0.482 / 0.490 / 0.493 / 0.489 / 0.474 / 0.489 | 14.67 / 78.94 / 10.95 / 15.53 / 13.48 / 12.12 | |
| 30, 32 | x2, x3 (encoder heads spared, mid decoder harder) | 0.507 / 0.505 | 12.46 / 13.36 | |
| 33 | encoder FFN layers 20-31 keep 3072 | 0.920 | 9.86 | solo |
| 34, 35 | c75b, c75d | 0.750 / 0.740 | 7.35 / 6.96 | |
| 36 | x4 | 0.503 | 11.50 | chosen for 0.5 |
| 37, 38, 40, 41, 45 | 0.33 attempts y2, y3, y4, y5, y8 | 0.339 / 0.331 / 0.336 / 0.336 / 0.336 | 100.0 / 97.7 / 95.1 / 103.5 / 109.7 | |
| 39 | y1 | 0.367 | 64.75 | |
| 42 | c75f | 0.740 | 6.70 | |
| 43, 44, 46, 47 | `shrink.py` at 0.75, 0.5, 0.33, 0.25 | 0.756 / 0.503 / 0.334 / 0.238 | 6.52 / 11.50 / 92.59 / 100.0 | delivered |
| 48 | L1 (0.75 plan + cheap decoder cuts only) | 0.607 | 8.21 | |

`exp/` holds every cuts file, its spec and the full log.

## Method notes

- FFN unit score, decoder: `||fc2 column|| x mean positive output`, where mean positive output is
  (mean_abs + mean_act) / 2. Encoder: `||fc2 column|| x (mean_abs x (0.2 + fire_rate) + gap)`.
- Head rule, decoder: output norm divided by an estimated residual norm at that layer (0.75 at the input,
  then every head norm and FFN active part added in quadrature). Encoder: share of squared norm per layer,
  since I had no residual estimate there.
- I chose which parts to remove from the statistics and from measured CER. No weight value was searched,
  fitted or rescaled.
- The 0.5 plan was picked among six measured plans of the same size, so its 11.50 carries a little selection
  optimism; the 0.75 plan was fixed before its final measurement.

## Lessons for the text-to-speech study

1. **Check that every statistic is averaged over the same positions.** Padding or silence frames dominated
   one mean here and wrecked the constant compensation. For a speech generator the analogue is text padding,
   silence frames and classifier-free-guidance null inputs. Collect per-position-type means, or at least a
   variance, so a unit that is constant can be told apart from one that switches between two states.
2. **Collect variance, not just mean and mean |x|.** The whole feed-forward ranking had to be guessed from
   first moments. A per-unit standard deviation on the target language would have made the dense late layers
   rankable.
3. **Scale importance by the residual stream.** Absolute output norm is misleading across depth; early
   layers work at a scale ten times smaller than late ones. Record the residual norm per layer.
4. **Silent-on-target units are the only free lunch, and they sit where the input is processed.** Here that
   was the early encoder (audio). In a generator I would look for them where text is read, and expect the
   layers that produce the output signal to be dense, like the late encoder was here.
5. **The side that produces the language-specific output is the fragile one.** Late decoder layers here. In
   a generator the acoustic output side is shared across languages and the text side is language-specific,
   so the cheap and expensive zones may swap; measure zone by zone before spending the budget.
6. **Use soft removal with the mean kept.** Emptying a layer but keeping its FFN mean was tolerated for up to
   8 mid decoder layers; hard-dropping early layers was catastrophic.
7. **Budget for cliffs and compounding.** Single-cut probes underestimate combined cost by about 3x. Measure
   combined plans early, and use zone-restore ablations on a combined plan; four of those told me more than
   the ten single-cut probes before them.
8. **Vocabulary pruning also shapes failure.** A collapsed decoder loops on whatever cheap tokens remain.
   For a generator, the output codebook or phoneme set left in place decides what garbage sounds like.
9. **Expect about 0.75 to be free and 0.5 to hurt without training.** A constant-per-layer compensation was
   not enough below about 0.6 here. If the generator study needs 0.33 or less, plan for a stronger permitted
   compensation or for retraining.
10. **Save every measurement's full output to a file.** I lost one of 60 calls to a truncated pipe.
