# Notes: cutting Whisper large-v3 down to Farsi by removal only

Full model: 1,543,490,560 parameters, practice CER 6.6%. The bar is 7.6% (full + 1.0).
43 of the 60 measure calls were used. Every call is logged in `runs/*.log` with its cuts file.

## Result

| fraction asked | parameters | fraction got | practice CER (measured) | predicted test CER | meets the bar? |
|---|---|---|---|---|---|
| 0.75 | 1,155,804,777 | 0.749 | 6.69% | full-model test CER + 0.2 (about 6.9%) | yes |
| 0.66 (extra) | 1,023,296,076 | 0.663 | 7.02% | full + 0.6 (about 7.3%) | yes, with little margin |
| 0.60 (extra) | 939,164,683 | 0.609 | 7.53% | full + 1.2 (about 7.9%) | borderline, probably just misses |
| 0.50 | 780,281,555 | 0.506 | 9.97% | full + 4.5 (about 11%, range 9-14) | no |
| 0.33 | 506,286,563 | 0.328 | 79.6% | 80-100% | no, not a working recognizer |
| 0.25 | 388,959,479 | 0.252 | 105% | about 100% | no, output is empty or garbage |

The test predictions assume the full model scores about the same on the test audio as on the practice
clips (6.6%); if it does not, shift them by the difference. I add a little to each practice number
because the removed units and heads were picked from statistics of the same 100 practice clips, and
because damaged models fall into repetition loops on single clips, which makes CER jumpy.

Honest summary: with removal only, the model shrinks to about two thirds for free, to about 0.6 at the
edge of the bar, and to 0.5 at +3.4 CER points. I found no way to reach 0.33 or 0.25 that still
transcribes. The smallest setting that still produced readable Farsi was 0.46 at 16.6% CER.

## Where Farsi lives, and what was removed

**Vocabulary.** Only 198 distinct tokens appear on the practice clips, and all of the Farsi text comes
from about 350 Arabic-script tokens plus digits and punctuation. Keeping 1,291 rows (Arabic-script
pieces, ZWNJ, digits, ASCII punctuation, the single bytes that complete split characters, special ids
50257-50364) and removing the other 50,575 costs nothing (6.55%) and saves 4.2% of the model.

**Dead feed-forward units.** Half of the encoder's units and a third of the decoder's never fire on
Farsi, and most of those never fire in the five contrast languages either: they are dead for
everything, not for "other languages". They are concentrated in encoder layers 1-13 (3,000-4,300 of
5,120 dead per layer) and decoder layers 0-5. Encoder layers 25-31 and decoder layers 24-31 have none.
- Removing encoder units that never fire AND have mean |output| <= 0.003 (56,215 units, 9.3% of the
  model) is free (6.61%).
- Removing every never-firing unit is NOT free (8.49%): units that sit in the negative lobe of GELU
  without ever crossing zero still carry signal. In the encoder this was the costly part (+4.5 points
  when added to the 0.5 recipe).
- Ranking by mean |output| is worse than ranking by firing (10.2% at a smaller cut): quiet units that
  fire rarely matter, loud units that sit at a constant value do not.
- Decoder: the lowest-variance units (two-state variance estimate, 1% budget per layer, 37,800 units)
  are free on their own (6.58%); a 10% budget costs +0.8.
- The ffn_mean compensation is essential: the same encoder cut gives 8.0% with it and 99.7% without.

**Heads.** Cross-attention is almost off in decoder layers 0-5 and concentrated in one or two strong
heads per layer from layer 6 on (layer 6: 1.70, layer 10: 2.03 mean output norm, against 0.05 for the
rest). Removing every decoder head with mean output norm below 0.1 (322 cross + 116 self heads, 9.3% of
the model) is free (6.61%). Removing encoder heads below 0.2 (213 heads, 4.5%) is free (6.62%).
The thresholds are sharp: cross heads below 0.2 cost +4.1, decoder self heads below 0.2 collapse the
model, encoder heads below 0.25 cost +2.5.

**Layers.**
- Decoder layers 11-20 can be deleted at about +0.25 points per layer (8 layers: +2.0, 10 layers: +2.65),
  and it does not matter much which of them (a hand-picked "weak cross-attention" set did no better
  than the contiguous block). Layer 9 can go too.
- Decoder layer 10 (the strongest cross head) and layer 21 are critical: including either in the
  deleted block gives repetition loops (69% and 29%).
- Decoder layers 1-5 look idle (dead units, silent cross-attention, small self-attention) but deleting
  them gives empty output. Small norm did not mean unimportant there.
- Late decoder layers (22-31) fire more on Farsi than on English or Mandarin (0.047 against 0.030 in
  layer 28) and are needed; deleting layer 28 alone costs +1.4.
- The encoder does not tolerate layer deletion: layers 4-11 gave 19%, four alternating late layers 55%.
- Stripping a layer to its biases plus the ffn_mean vector ("hollow" layer) is far worse than deleting
  it (39% against about 10%).

**The encoder is the floor.** After the free cuts the encoder is 404M parameters (0.26 of the original)
and every further cut is expensive: halving the feed-forward width of layers 20-31 costs +6 points,
a 5% variance budget collapses it. That is why 0.33 and 0.25 fail: 0.33 leaves about 110M for the whole
decoder, and 0.25 is smaller than the encoder alone.

## What each delivered size contains (cuts.json, built by build_cuts_json.py)

- 0.75: vocabulary + dead encoder units (<= 0.003) + decoder heads below 0.1 + encoder heads below 0.15.
- 0.66: the same with encoder heads below 0.2 and the lowest-variance decoder units (1% budget).
- 0.60: 0.66 plus decoder layers 14, 15, 17, 18 deleted.
- 0.50: 0.66 plus decoder layers 9 and 11-20 deleted, dead-unit threshold 0.01.
- 0.33 and 0.25: the 0.5 pattern pushed until the size fits (5-10% variance budget in the encoder, 20%
  in the decoder, more heads, layer 28). They meet the size and nothing else.

`shrink()` picks the largest prepared size that does not exceed the requested fraction.

## Mistakes worth knowing about

- My first unit score (variance proportional to 1/p - 1) goes to zero for units that are always on, so
  it removed the dense units of encoder layers 0-1 and the model collapsed (99%). The score is kept in
  make_cuts.py as "v1" for the record.
- Allocating units across layers by each layer's share of total score is unstable when one unit
  dominates a layer (encoder 20 has one giant always-on unit); totals are now clipped at the 99th
  percentile.
- Costs compound faster than they add. Five cuts that were each free cost +0.47 together, and a cut
  that cost +0.8 alone cost +2.1 after layers had been deleted, likely because the stored unit means
  no longer match the shifted activations.

## Lessons for the text-to-speech study

1. Start with the cuts that are free by construction: vocabulary rows of other scripts, units that are
   dead on everything, heads with near-zero output. Here they gave a third of the model. Expect the same
   in a multilingual generator's text side; check the acoustic side separately.
2. Do not trust activity magnitude. Rank units by how much their output VARIES once the mean is folded
   into the bias, and ask for second-moment statistics (mean of the squared output) up front. I had to
   guess variance from mean, mean |x| and firing rate, and the first guess was badly wrong.
3. Measure each part of the network on its own before combining. The side that consumes the signal
   (here the encoder) was fragile and the side that produces tokens (the decoder) was redundant in its
   middle layers. In a speech generator the roles are swapped, so test rather than assume which side
   is which.
4. Statistics averaged over padding are misleading. Two thirds of the encoder frames here are silence,
   so "mean output" is mostly the silence value. Collect statistics on content frames only.
5. Deleting a block of mid layers cleanly beats thinning every layer, and beats replacing layers by
   their mean. Find the critical layers first (here the ones with a single dominant cross-attention
   head, and the layers at both ends) by deleting blocks that include and exclude them.
6. Early layers that look idle can be essential. Test deletion before believing a norm.
7. Watch for style drift, not only errors: after removing cross heads the model began spelling numbers
   out in words instead of digits, which CER counts as errors. A generator will have analogous drifts
   (prosody, speaker) that an error metric may over- or under-count.
8. Damage shows up as repetition loops, which push CER above 100%. A metric capped per clip, or a count
   of looping clips, would separate "worse" from "broken".
9. Removal alone ran out at about 0.6 of the original size. Reaching a third or a quarter will need
   some form of repair (the rules here forbade it), so plan the next study around that.

## Files

- `shrink.py`, `cuts.json`: the deliverables.
- `make_cuts.py`: recipe -> cuts file (unit scores, head thresholds, vocabulary list, compensation).
- `build_cuts_json.py`: the six recipes.
- `an_ffn.py`, `an_heads.py`, `an_vocab.py`, `unit_var.py`: analysis scripts (unit_var.py is a Gaussian
  variance model that fitted poorly and was not used).
- `runs/`: every measured cuts file and its log.

## Measure calls

| call | run | what | fraction | CER |
|---|---|---|---|---|
| 1 | a_vocab | vocabulary only | 0.958 | 6.55 |
| 2 | b_ffn25 | 25% of units, v1 score (bug) | 0.550 | 99.0 |
| 3 | c_enc30 | encoder units 30% uniform | 0.768 | 45.6 |
| 4 | e_tau0 | all never-firing units | 0.741 | 8.49 |
| 5 | f_share05 | 5% activity-mass budget | 0.774 | 10.22 |
| 6 | g_vshare01 | 1% variance budget, both sides | 0.752 | 8.26 |
| 7 | h_enc_v01 | same, encoder only | 0.816 | 8.03 |
| 8 | i_dec_v01 | same, decoder only | 0.895 | 6.58 |
| 9 | j_enc_dead | dead encoder units | 0.865 | 6.61 |
| 10 | k_ed003_dv10 | dead encoder + decoder 10% budget | 0.728 | 7.38 |
| 11 | l_dheads10 | decoder heads < 0.1 | 0.865 | 6.61 |
| 12 | m_dheads20 | decoder heads < 0.2 | 0.778 | 111 |
| 13 | n_eheads20 | encoder heads < 0.2 | 0.913 | 6.62 |
| 14 | o_dc20_ds10 | cross < 0.2, self < 0.1 | 0.835 | 10.71 |
| 15 | p_combo1 | all free cuts together (= 0.66) | 0.663 | 7.02 |
| 16 | q_dropd12_19 | + delete decoder 12-19 | 0.556 | 9.02 |
| 17 | r_drope4_11 | + delete encoder 4-11 | 0.627 | 19.16 |
| 18 | s_dropd6_21 | + delete decoder 6-21 | 0.465 | 244 |
| 19 | t_dropd1_5_12_19 | + delete decoder 1-5, 12-19 | 0.530 | 95.1 |
| 20 | u | 12-21 deleted + more trims | 0.476 | 41.1 |
| 21 | v | + delete decoder 12-21 | 0.526 | 29.1 |
| 22 | w | 12-19 + encoder heads 0.25 + decoder 5% | 0.503 | 13.63 |
| 23 | x1 | 12-19 + encoder heads 0.25 | 0.536 | 11.49 |
| 24 | y1 | + delete decoder 11-20 | 0.529 | 9.67 |
| 25 | y2 | + delete decoder 9-20 | 0.507 | 68.9 |
| 26 | y3 | 11-20 and 28 | 0.513 | 11.11 |
| 27 | y4 | 11-20 + small trims | 0.512 | 10.47 |
| 28 | z1 | + delete encoder 21, 23, 25, 27 | 0.453 | 54.7 |
| 29 | a33 | 0.33 candidate (= 0.33) | 0.328 | 79.6 |
| 30 | b1 | 0.5 recipe + encoder 5% budget | 0.432 | 99.4 |
| 31 | b3 | 0.5 recipe + late encoder width halved | 0.462 | 16.6 |
| 32 | c33 | 0.33 candidate 2 | 0.343 | 142 |
| 33 | b2 | 0.5 recipe + heavy decoder thinning | 0.408 | 197 |
| 34 | h1 | hollow layers 11-20 instead of deleting | 0.501 | 39.2 |
| 35 | h_enc_v01_nocomp | call 7 without compensation | 0.816 | 99.7 |
| 36 | e60 | free cuts + delete 14, 15, 17, 18 (= 0.60) | 0.609 | 7.53 |
| 37 | y5 | y1 + all never-firing encoder units | 0.490 | 14.19 |
| 38 | y6 | delete 9, 11-20 (= 0.50) | 0.506 | 9.97 |
| 39 | d33 | 0.33 candidate 3 (more layer deletion) | 0.367 | 62.6 |
| 40 | shrink.py 0.75 | final | 0.749 | 6.69 |
| 41 | pA | delete 8, 9, 11, 14, 15, 17, 18, 20 | 0.561 | 9.42 |
| 42 | shrink.py 0.25 | final | 0.252 | 105 |
| 43 | shrink.py 0.5 | final | 0.506 | 9.97 |
