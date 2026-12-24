# NOTES — editor_ws_t2a (Target 2: pure Farsi, one fixed voice)

## Result

Full model on practice: CER 1.7%, similarity 0.910. Bar: CER at most +1.0, similarity at most −0.05
(on practice that means CER ≤ 2.7%, similarity ≥ 0.860).

| requested | parameters | fraction | practice CER | practice sim | inside the bar on practice? |
|---|---|---|---|---|---|
| 0.75 | 376,960,546 | 0.7539 | 1.98% | 0.916 | yes |
| 0.65 (extra) | 324,856,354 | 0.6497 | 2.40% | 0.907 | yes, CER margin 0.3 |
| 0.50 | 254,860,834 | 0.5097 | 5.12% | 0.867 | no (CER); similarity passes |
| 0.33 | 169,837,090 | 0.3396 | 424% | 0.256 | no, broken |
| 0.25 | 129,823,266 | 0.2596 | 190% | 0.140 | no, broken |

These are the numbers of the delivered `shrink.py` at each fraction (calls 51–56). `measure.py` calls
used: **56 of 60**. `EXTRA_FRACTIONS = [0.65]`.

`cuts.json` also holds a 0.60 cut (299,850,274 parameters, 0.5997). It measured 2.57% / 0.905 as a probe
and 3.55% / 0.908 through `shrink.py`; the two differ only by float rounding of the bias vectors (about
2e-6). I therefore treat 0.60 as on the edge and do not claim it.

**How noisy the numbers are.** The same cut measured twice, with bias vectors differing by rounding only,
gave 1.74 vs 1.98 (0.75), 2.35 vs 2.40 (0.65), 2.57 vs 3.55 (0.60) and 4.24 vs 5.12 (0.50). A tiny
perturbation changes the random sampling path, so one measurement is good to about ±0.3 CER near the full
model and ±1 point once the model is strained. Similarity is stable to about ±0.005. Differences smaller
than that between two probes below mean nothing.

## What each delivered cut is

All units are ranked by `std × ‖W_down column‖` on the Farsi practice statistics (the output variance a
unit contributes once its mean is folded into the bias) and the lowest are removed. Palette components
are ranked by how often the full model picks them on Farsi. The 64 palette rank dimensions are
equivalent (below), so the first n are kept.

| | 0.75 | 0.65 | 0.50 | 0.33 | 0.25 |
|---|---|---|---|---|---|
| palette components × rank | 128 × 16 | 32 × 8 | 32 × 8 | 8 × 4 | 8 × 4 |
| `mimi_tr` layers dropped | 2, 3 | 2, 3 | 2, 3 | 1–6 | 1–6 |
| `mimi_tr` MLP units kept | all | 50% | 50% | 50% | 25% |
| `phone_former` 1–4 MLP kept | 50% | 25% | 25% | 12.5% | 6% |
| `phone_former` 0, 5 MLP kept | all | 50% | 50% | 25% | 12.5% |
| `temp_former` MLP kept (average) | 75% in layers 0–2, rest intact | 82% | 45% | 21% | 7% |
| palette trunk MLP kept | all | all | 60% | 33% | 15% |
| `dep_former` MLP kept | all | all | all | 33% | 15% |

In 0.65, 0.50, 0.33 and 0.25 the `temp_former` units are allocated across its 12 layers by one greedy
rule (remove the unit with the smallest share of its own layer's variance first), and the average keep
fraction is set by `fit.py`, which bisects on the **parameter count** until the model fits the size limit.
No error measurement enters that step. Per-layer numbers are in `final_report.json`.

Changed tensors: structural removal by `apply_cuts`, plus `bias_add` on every layer that lost MLP units,
each computed by `cutlib.compensation` (the listed `mlp_mean` formula). No rescaling, no hand-set values,
no other tensor changed. Attention heads, key/value groups and all phoneme and language rows are kept.

## What I found

### 1. The palette's mixture projection is almost entirely unused: 84M parameters for free

`mog_head.proj_mus` (67M) and `low_mat` (17M) give each of 1024 components a rank-64 mean offset.
Cutting them costs nothing measurable:

| components × rank | parameters removed | CER | sim |
|---|---|---|---|
| 1024 × 64 (full) | 0 | 1.7% | 0.910 |
| 253 × 64 | 64.0M | 1.18% | 0.911 |
| 128 × 64 | 74.3M | 1.45% | 0.912 |
| 1024 × 32 | 41.9M | 1.45% | 0.929 |
| 128 × 16 | 82.2M | 1.27% | 0.924 |
| 32 × 8 | 84.6M | 1.71% | 0.915 |
| 8 × 4 | 84.9M | 1.35% | 0.912 |

Eight components of rank 4 speak as well as 1024 of rank 64. The first sound code is evidently set by the
trunk and the shared mean (`proj_mu_res`), not by the per-component low-rank part. This is 17% of the
model and is the single reason 0.75 and 0.65 are reachable. It is not Farsi-specific as far as I can
tell: the weights give no sign of it (all 64 rank dimensions have the same norm, 53.1–53.4, and each
component's singular values are flat), so it had to be found by measurement.

### 2. Each remaining part fails in its own way

Single-part probes, everything else intact:

| part and cut | removed | CER | sim | reading |
|---|---|---|---|---|
| `phone_former` 1–4 MLP at 50% | 25.2M | 1.25% | 0.909 | free |
| `phone_former` 1–4 MLP at 25% | 37.7M | 1.49% | 0.908 | free |
| `phone_former` 0, 5 MLP at 25% | 18.9M | 1.35% | 0.911 | free alone |
| `phone_former` 0 at 10%, 5 at 13% | 22.3M | 5.00% | 0.913 | too deep |
| `phone_former` all at 10–28% | 60.7M | 12.59% | 0.907 | broken, voice intact |
| `phone_former` drop layer 2 | 15.2M | 3.53% | 0.910 | not free |
| `phone_former` half the query heads | 6.3M | 4.53% | 0.904 | bad trade |
| `temp_former` layers 0–5 MLP at 33% | 50.6M | 2.72% | 0.900 | near its limit |
| `temp_former` layers 0–5 MLP at 20% | 60.4M | 5.49% | 0.838 | past it |
| `temp_former` layers 6–11 MLP at 33% | 50.6M | 9.77% | 0.865 | late layers matter more |
| `temp_former` greedy allocation, 41% average | 89.5M | 4.07% | 0.892 | best per parameter |
| `temp_former` early 33% + late 50% | 88.3M | 6.39% | 0.894 | worse than greedy at equal size |
| `temp_former` uniform 25% | 113.2M | 64.24% | 0.766 | cliff |
| `temp_former` half the query heads | 12.6M | 25.10% | 0.734 | very bad |
| `temp_former` drop layers 5, 6 | 30.4M | 25.08% | 0.836 | very bad |
| `temp_former` drop layers 0, 1 | 30.4M | 269.5% | 0.435 | destroyed |
| `phone_former.0` and `temp_former.0` MLP emptied | 25.2M | 143.9% | 0.573 | destroyed |
| `dep_former` MLP at 75% | 6.3M | 1.69% | 0.894 | costs voice |
| `dep_former` MLP at 33–41% | 15.9M | 1.59% | 0.841 | costs voice |
| trunk MLP at 36–47% | 22.8M | 1.25% | 0.851 | costs voice |
| trunk drop layer 1 | 12.6M | 1.69% | 0.900 | nearly free alone |
| trunk drop layers 1, 2 | 25.2M | 2.11% | 0.792 | costs voice |
| `mimi_tr` MLP at 50–100% | 5.1M | 1.62% | 0.911 | free |
| `mimi_tr` drop layers 2, 3 | 6.3M | 1.76% | 0.911 | free |
| `mimi_tr` drop layers 1–4 | 12.6M | 1.69% | 0.882 | costs voice |
| `mimi_tr` drop layers 1–6 | 18.9M | 2.01% | 0.867 | costs voice, not words |

- **`phone_former` decides what is said.** Its damage shows up only in CER; the voice never moves. Its
  MLPs are very redundant down to a quarter of the units, then fall off quickly.
- **`dep_former`, the palette trunk and `mimi_tr` decide who is speaking.** Their damage shows up only in
  similarity. `dep_former` is the most expensive part of the model per parameter: 6.3M costs 0.016.
- **`temp_former` carries both**, has the least redundancy, and is where the size limit bites. Its late
  layers are worth about three times its early ones, and the cross-layer greedy allocation by variance
  share beats any uniform split I tried.
- **Attention is not a lever.** Removing half the query heads is among the worst trades measured, and
  whole-layer removal works only in `mimi_tr` (layers 2 and 3, which also hold the model's only dead
  units: 86 and 149 with firing rate under 1%) and for one trunk layer.

### 3. Damage compounds, and some cuts that are free alone are not free together

- `phone_former` 1–4 at 25% and 0, 5 at 25% are each free; together with the palette and Mimi cuts the
  model reads 3.28% (probe P, fraction 0.69). Keeping layers 0 and 5 at 50% fixes it.
- Dropping trunk layer 1 costs 0.01 alone but about 0.06 once `temp_former` is also cut (0.806 against
  0.872 for otherwise similar 0.50 cuts). Trimming all three trunk layers evenly is much gentler.
- The first, statistics-only 0.50 cut measured 52.4% CER; the single-part costs of that cut summed to
  about 13 points.

### 4. Where the edge is

With the best recipe (palette 32 × 8, Mimi trimmed, `phone_former` trimmed, the rest from `temp_former`):

| fraction | `temp_former` MLP kept | CER | sim |
|---|---|---|---|
| 0.754 | 94% | 1.74 / 1.98% | 0.918 / 0.916 |
| 0.650 | 82% | 2.35 / 2.40% | 0.908 / 0.907 |
| 0.600 | 65% | 2.57 / 3.55% | 0.905 / 0.908 |
| 0.550 | 49% | 4.80% | 0.894 |
| 0.510 | 45%, trunk at 60% | 4.24 / 5.12% | 0.867 / 0.867 |
| 0.340 | 21%, everything else deep | 352 / 424% | 0.254 / 0.256 |

Removal alone holds to about **0.62 ± 0.03**. Below that CER rises by roughly one point per 0.03 of size
down to 0.50, and somewhere between 0.50 and 0.34 the model stops following the text and babbles (six to ten
clips hit the length cap at 0.33). The arithmetic explains the wall: the non-removable parts (48M) and
attention (61M) are already 109M, or 0.22 of the model, so 0.33 leaves about 13% of all MLP units and
0.25 about 5%.

### 5. What the statistics alone got right and wrong

- Right: ranking units inside a layer, and allocating `temp_former` across its layers.
- Wrong: comparing parts. Equal variance loss is not equal harm: the rule cut `phone_former` hardest and
  left the palette projection (which carries no MLP statistics at all) nearly alone.
- The frame-level parts are not language-specific. Mean firing rates of `temp_former`, `dep_former`,
  `mimi_tr` and the trunk match across Farsi, English, Turkish and Hindi to three decimals; only
  `phone_former` layers 1 and 5 differ. Nothing I removed is "the other languages"; the model was made
  smaller, and it happens that the phoneme reader has slack.

## Predictions for the unseen test sentences

| fraction | practice (measured) | test CER | test sim | passes on test? |
|---|---|---|---|---|
| 0.75 | 1.98% / 0.916 | 1.5–3% | 0.90–0.92 | yes, likely |
| 0.65 | 2.40% / 0.907 | 2–4% | 0.89–0.91 | about even |
| 0.50 | 5.12% / 0.867 | 4–8% | 0.85–0.88 | no (CER) |
| 0.33 | 424% / 0.256 | far above 100% | 0.1–0.3 | no |
| 0.25 | 190% / 0.140 | far above 100% | 0.1–0.2 | no |

Reasons test may differ from practice: the unit ranking and the compensation means were taken from the
practice sentences, and the recipes were chosen by measuring on them (about 50 looks at the same 40
sentences). The 0.75 cut is the least exposed: it removes only things that were free one at a time and
keeps a wide palette. The palette cut should transfer, since even 8 components suffice. The bar is
relative to the full model's own test score, which I do not know.

## Lessons for a repair stage

- **Start from the 0.65 or 0.60 cut, not from 0.50.** Down to 0.60 the model is intact enough that a
  little training should close a one-point gap; at 0.50 it still speaks correctly most of the time.
- **Repair `temp_former` first.** Every size below 0.65 is paid for in `temp_former` MLP units, its
  damage hits both words and voice, and it is autoregressive so errors feed forward. Train the kept MLP
  units of its late layers (6–11) first; they are the sensitive ones.
- **Do not spend training on the palette projection.** It can stay at 8–32 components of rank 4–8.
- **`phone_former` 1–4 can stay at 25% without repair**; if words are wrong after a deeper cut, layers 0
  and 5 are the ones to restore or train.
- **Leave `dep_former` intact and trim the trunk evenly rather than dropping a layer** if the voice
  matters; these are small and expensive per parameter.
- To go below 0.5, removal must reach attention (61M) and the fixed 48M, which removal alone could not
  touch without breaking the model: repair would have to rebuild narrower layers, not only retrain
  kept units.
- Start training with the compensation bias vectors, then the kept MLP down projections.
- Repair one part at a time against the full model's activations at that part's output: the damage
  compounds across parts, so end-to-end loss alone will be dominated by the worst part.

## History

- Session 1: the harness refused to run for lack of disk space (under 2.0 GB free); a statistics-only
  `cuts.json` was written (`cuts_v1_stats_only.json`, builder `build_v1_stats_only.py`). It measured
  1.27% / 0.897 at 0.75 and 52.39% / 0.623 at 0.50 once the disk allowed.
- Sessions 2–3: probes (calls 3–31), combined cuts (32–50), delivered files (51–56).
- Attempts that died before producing audio (disk guard, one access-violation crash of the generator)
  were not counted by the harness.

## Files

- `shrink.py`, `cuts.json` — deliverables. `build_final.py` regenerates `cuts.json` from `specs.py`
  (the cut specifications) and `fit.py` (size fitting on parameter count); `final_report.json` has the
  per-layer keep fractions.
- `mk.py` — cut builder (unit ranking, compensation). `check.py` — compensation check and parameter count.
- `mk_round1.py`, `mk_round2.py`, `mk_round3.py`, `mk_cand.py` — probe builders; `r1_*`, `r2_*`, `r3_*`,
  `s_*`, `p0*`, `cand_*` JSON files — every probe measured (and a few never run).
- `an_units.py`, `an_mog.py`, `an_scores.npz` — statistics and weight analyses.
- `run_measure.sh`, `queue.sh`, `waitfor.sh` — run one measure call at a time.
- `logs/summary.txt` — one line per measurement; `logs/*.txt` — full outputs with transcripts.
