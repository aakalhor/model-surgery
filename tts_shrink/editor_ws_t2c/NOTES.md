# NOTES — cutting VoXtream3 (fixed voice) down to a Farsi-only speech generator, no training

51 of the 60 `measure.py` calls were used. Every experiment's cut file is in `exp/`, its full log in
`logs/`, and one line per experiment (with the share of MLP output variance each cut removed) in
`results_table.txt`. Scripts: `cutbuild.py` (unit scores, selection, compensation), `combo.py` /
`combo2.py` (configurations), `budget.py` (parameter count, matches the harness exactly), `an_overview.py`,
`an_var.py`, `final.py` (writes `cuts.json`).

## What is delivered

| requested | params | fraction | practice CER | practice speaker sim | verdict |
|---|---|---|---|---|---|
| full model | 500,036,130 | 1.000 | 1.71 % | 0.910 | reference |
| 0.75 | 379,371,042 | 0.7587 | 1.22 % | 0.918 | as good as the full model |
| 0.70 (extra) | 354,917,922 | 0.7098 | 1.69 % | 0.912 | as good as the full model on practice; little margin |
| 0.50 | 254,891,554 | 0.5097 | 6.71 % | 0.818 | NOT as good: intelligible, clearly degraded |
| 0.33 | 169,370,146 | 0.3387 | 311 % | 0.230 | broken (babble) |
| 0.25 | 128,603,682 | 0.2572 | 252 % | 0.195 | broken (babble) |

All five were measured exactly as delivered (0.75, 0.5, 0.25 through `measure.py shrink.py f`; 0.70 and 0.33
as the identical cut files `exp/e42_edge71.json` and `exp/e43_33p.json`, checked equal to the entries in
`cuts.json`). `EXTRA_FRACTIONS = [0.70]`.

**Where the edge is:** between 0.71 (passes on practice) and 0.65 (CER 3.18 %, sim 0.904: fails CER by
about half a point). Removing parts alone stops working at roughly 2/3 of the model. Below that, quality
falls fast: 0.57 gives CER 4.3–4.8 %, 0.51 gives 6–8 % with similarity 0.78–0.82, and 0.34 is babble.

What each configuration removes (kept share of MLP units per part; everything else untouched):

| size | palette | phone_former MLPs | temp_former MLPs | dep_former MLPs | palette trunk MLPs | mimi_tr |
|---|---|---|---|---|---|---|
| 0.75 | 128 comps, rank 16 | 85 % | 82 % | all | all | all |
| 0.70 | 32 comps, rank 4 | 80 % | 70 % | all | all | all |
| 0.50 | 32 comps, rank 4 | 45 % | 45 % | layer 0 all, layer 1 60 % | layer 0 30 %, layer 1 75 %, layer 2 all | MLP 12.5 %, 4 of 8 heads |
| 0.33 | 32, rank 4 | 20 % | 25 % | 22 % | layer 0 8 %, layers 1–2 20 % | MLP 12.5 %, 2 of 8 heads |
| 0.25 | 32, rank 4 | 8 % | 10.5 % | 8 % | layer 0 3 %, layers 1–2 6 % | MLP 6 %, 1 of 8 heads |

No layer is dropped, no former attention head or key/value group is removed, no embedding row is removed.

### Changed tensors, and the audit
The only edits are `cutlib.apply_cuts` removals plus `bias_add` vectors. Every `bias_add` is the listed
`mlp_mean` formula, `W_down[:, removed] @ mean_act[removed]`, computed in float64 from the original
down-projection and `stats/practice_fa.npz` (`cutbuild.comp`); I checked it against
`cutlib.compensation` on four layers (max difference 1e-4 on values of size 250, i.e. float32 rounding of the
harness's own arithmetic). No other tensor value is changed: no rescaling, no hand-set values.
`shrink.py` reads only `cuts.json`, is deterministic and loads no audio.

## How units were chosen
Score of an MLP unit = (std of its activation on Farsi speech frames, `mlp.std`) x (norm of its
down-projection column; for `mimi_tr` multiplied by `layer_scale_2`). With the mean compensation in
place, removing a unit leaves an output error whose RMS is exactly this score, so score² is the output
variance the unit carries. Inside a part, units of all layers are ranked together by score² divided by
their own layer's total, and the lowest are removed (`cutbuild.select`). This follows the earlier
study's lesson: the spread, not the mean, decides. Palette components are ranked by how often the full
model picks them on Farsi (ties by the other languages); the palette rank dimensions all have the same
weight norm (53.2 ± 0.1 in `low_mat`), so there is nothing to choose between them and the first ones are kept.
Mimi heads are ranked by out_norm² + out_norm_std².

## What I found (each line is one or more measurements, practice sentences; baseline 1.71 % / 0.910)

Noise first: identical-quality models differ by about ±0.4 CER points and ±0.01 similarity between runs
(e.g. palette-only cuts gave 1.08, 1.45, 1.59, 1.27, 1.49 % and 0.910–0.924).

1. **The palette's components are almost entirely unused weight.** 1024 → 256 → 128 → 32 components, and
   rank 64 → 16 → 4, changed nothing (32 comps + rank 4: 1.49 % / 0.913). The full model picks 560
   components on Farsi, but 32 are enough. This alone is 84.7 M parameters (17 % of the model) for free.
   The palette trunk in front of it is NOT free (point 5).
2. **Whole layers cannot be removed anywhere.** Dropping `temp_former` layer 0 → CER 227 %; layer 5 → 130 %;
   `phone_former` layer 0 → 158 %; `phone_former` layer 2 → 3.5 %; last palette-trunk layer → 2.6 % / 0.885;
   `mimi_tr` layers 0–1 → 1.8 % / 0.889. Per parameter saved, removing MLP units with the mean
   compensation was always cheaper than dropping a layer.
3. **Attention is not where the slack is.** Keeping the 8 strongest of 16 query heads in every
   `temp_former` layer (only 12.6 M saved) → CER 14.2 % / 0.783. Head output norms are flat within a
   layer, with no group that is clearly idle. Only `mimi_tr` tolerates losing heads (4 of 8 + MLP at 25 %:
   1.71 % / 0.896). Attention is 61 M parameters that stay, which is one reason 0.33 is out of reach.
4. **`temp_former` (the main model) decides intelligibility and breaks abruptly.** All MLPs at 50 %:
   3.0 % / 0.898; at 25 %: 94.8 % (babble). By thirds, at 25 % kept: layers 0–3 → 2.1 % / 0.890; layers 4–7 →
   3.9 % / 0.912 (content only, voice intact); layers 8–11 → 9.5 % / 0.757 (content and voice). Mild cuts
   are free: layers 4–7 at 60 % (1.54 %), layers 8–11 at 70 % (1.35 %). Early layers carry the least, late
   layers carry both text and voice. But the free cuts do not add up: each alone is free, all together
   (plus phone 70 %) at 0.654 give CER 3.2 %.
5. **Voice identity lives in the small acoustic parts, and they are expensive per parameter.**
   `dep_former` MLPs at 25 % → CER unchanged, similarity 0.776; at 60 % → 0.882 (10 M saved for −0.028).
   Its layer 0 is more sensitive (40 % → 0.881) than layer 1 (40 % → 0.895). Palette trunk at 25 % → 0.821; at
   50 % → 0.868; the damage is in its last layers (layer 2 at 40 % → 0.876) while layer 0 is nearly free
   (40 % → 0.905). These cuts never hurt CER, only the voice. `mimi_tr` is the cheap one: MLP 25 % costs
   about 0.015–0.018 similarity for 12.6 M.
6. **Language-specific knowledge sits in `phone_former` layers 1–4 and nowhere else.** The ranking of
   units by Farsi activity agrees with the ranking from English/Turkish/Hindi for only 57–78 % of the top
   units in `phone_former` layers 1–4, but for 90–99 % in every other part (`temp_former`, `dep_former`,
   palette trunk, `mimi_tr`). So "keeping only Farsi" has real meaning only in the phoneme reader; the rest
   of the network is language-agnostic acoustics and cannot be shrunk by dropping other languages.
   Even there the saving is limited: phone MLPs at 70 % → free (1.59 %), 50 % → 2.3 %, 25 % → 7.3 %.
   `phone_former` layers 0 and 5 have very concentrated variance (12 % of units carry 92–97 %), but
   cutting them down to that (118 units in layer 0) was part of a configuration that gave CER 22 %, so the
   quiet units there still matter.
7. **How units are spread over layers hardly matters; how many are kept does.** At 0.57 (phone 50 %, temp
   50 %, mimi 25 %): share-ranked across layers 4.82 %, early/mid/late 35/50/65 % 4.38 %, the same number in
   every layer 4.31 % — all the same within noise. At 0.51, phone 45 / temp 45 (6.1–6.7 %) beat both
   phone 35 / temp 50 and phone 55 / temp 40 (7.8 % each).
8. **Errors compound.** In isolation the 0.5 configuration's parts would predict about CER 4 % and
   similarity 0.86; together they give 6.7 % / 0.818. Sums of single-part damages underestimate.

## Predictions

Practice numbers are optimistic for two reasons: the unit statistics come from the practice sentences
themselves, and I picked configurations by their practice score. I expect unseen sentences to be slightly worse.
"Full" below means the full model's own number on the test set (unknown to me; presumably near 1.7 % / 0.91).

| size | practice CER / sim (measured) | predicted test CER | predicted test sim | passes? |
|---|---|---|---|---|
| 0.75 | 1.22 % / 0.918 | full −0.3 … +0.5 (about 1.5–2.2 %) | full ± 0.01 (about 0.91) | yes, confident |
| 0.70 | 1.69 % / 0.912 | full +0.0 … +0.9 (about 1.7–2.6 %) | full −0.00 … −0.02 (about 0.90) | probably (about 2 in 3) |
| 0.50 | 6.71 % / 0.818 | 6–9 % | 0.79–0.83 | no (fails both) |
| 0.33 | 311 % / 0.230 | > 100 % | 0.2–0.3 | no, broken |
| 0.25 | 252 % / 0.195 | > 100 % | about 0.2 | no, broken |

(This target has no English-word criterion; English inside Farsi was not measured.)

## Lessons for a later repair stage (a little training)

Repair in this order:
1. **`temp_former` MLPs of the late layers (8–11) first, then 4–7.** They are the single point where the
   model goes from degraded to babble, and they carry both text and voice. In the 0.33 / 0.25 models nothing
   else is worth repairing until the main model produces stable frames again (CER above 100 % means the clips run on
   with extra speech; one 0.33 variant ran into the length cap on 27 of 40 clips, so knowing when to stop
   is among the first things lost).
2. **The acoustic tail next: `dep_former` (layer 0 before layer 1) and the last two palette-trunk
   layers.** They cost only similarity, not CER, they are small (25 M and 25 M), and the damage is smooth,
   so a small amount of training on the fixed voice should recover it. This is where the 0.5 model's
   similarity loss (0.82) comes from.
3. **`phone_former` MLPs.** Damage is graceful (25 % kept still gives CER 7 %) and the input is a small
   closed set (36 Farsi phoneme rows), so it should be the easiest to re-fit and the best place to take
   parameters from if repair is available.
4. **Do not spend repair on the palette components or on `mimi_tr`.** 32 components at rank 4 already lose
   nothing; `mimi_tr` at a quarter of its MLP and half its heads costs about 0.015 similarity.

Other advice: keep every layer and all former attention (a repair stage that wants to go below about 0.4
must shrink attention width or layer count, and that needs training from the start, since no training-free
removal of them survived); start a repair from the mean-compensated model, since the compensation is
what makes unit removal cheaper than any layer drop; and judge by combined runs, because single-part
measurements under-predict the combined damage.

## Things considered and not done
- Rescaling the output heads (which would act like a lower sampling temperature and might raise
  similarity) is a weight-value change whose size I could only justify by measuring, so I left it out.
- Embedding rows: removing unused phoneme/language rows saves 0.2 M at most and risks unseen test
  phonemes, so all rows are kept.
- Two early runs crashed inside the harness (access violation before any audio was made) and were not
  counted by the budget; the same cut files ran normally when repeated.
