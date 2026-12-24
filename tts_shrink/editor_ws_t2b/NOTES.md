# NOTES: cutting VoXtream3 to a pure-Farsi, one-voice model (Target 2, no training)

52 of the 60 `measure.py` calls used. Every call is logged in `runs/` (`mNN_*.json` is the cuts file,
`mNN_*.log` the output). Scripts: `an1.py`, `an2.py`, `an3.py` (statistics), `mk.py` (unit ranking,
compensation, cut builder), `spec.py` (recipes, exact parameter counter), `build_cuts.py` (writes `cuts.json`).

## Result in one table (practice sentences, measured)

Full model: CER 1.7 %, speaker similarity 0.910. Pass line on practice would be CER <= 2.7, similarity >= 0.860.

| requested | parameters | fraction | CER | similarity | state |
|---|---|---|---|---|---|
| 0.75 | 379,465,250 | 0.7589 | 1.54 % | 0.916 | as good as the full model |
| 0.50 | 255,006,242 | 0.5100 | 8.47 % | 0.840 | speaks, clearly degraded, fails both lines |
| 0.33 | 170,002,978 | 0.3400 | 297 % | 0.225 | broken (no speech) |
| 0.25 | 129,927,714 | 0.2598 | 251 % | 0.160 | broken (no speech) |

No clip hit the length cap in any of these four. `EXTRA_FRACTIONS` is empty.

**Where the edge is.** Clean down to about 0.74 (two different recipes at 0.738 and 0.759 both measured at
baseline quality). At 0.663 (`m51`) CER is 2.82 % with similarity 0.911: just past the CER line. At 0.51 CER is
8 to 11 % in four different recipes. So removal alone holds to roughly 0.70 and falls off fast below 0.66.

## Method

- No weight is fitted or searched. The only changed values are the listed `mlp_mean` bias vectors
  (`mk.comp`, checked against `cutlib.compensation`: max difference 1e-7). No rescaling, no other edits.
- MLP units are ranked inside a layer by `std(activation on Farsi) * ||W_down column||`: once the unit's
  mean is folded into the bias, that is the size of the error its removal leaves. Top-k are kept.
- Palette components are ranked by how often the full model picks them on Farsi practice.
- How many units each layer keeps was decided by measuring (allowed: which parts, not which values).

## What I found

**1. The palette (mixture head) is hugely redundant: free 74 to 80 M.**
Only 560 of 1024 components are ever picked on Farsi. Keeping 407 / 253 / 128 (count >= 2 / 5 / 10) gives CER
1.47 / 1.18 / 1.45 and similarity 0.910 / 0.911 / 0.912. The components dropped at 128 carried 30 %
of the original picks (3 % at 407, 13 % at 253), yet the model just uses a neighbour. Each component costs 82,944
parameters, so this is the single best cut. 64 components worked inside the 0.50 recipe; 32 is untested alone.
The 64 rank dimensions of the low-rank shapes are all equal by weight norm (`an3.py`), so there was no
informed way to pick dimensions and I left `mog_rank` alone (with few components it is worth little anyway).

**2. There is no "Farsi sub-network" in the acoustic parts.** Firing rates of `temp_former`, `dep_former`,
`mimi_tr` and the trunk are the same to three decimals on Farsi, English, Turkish and Hindi. Only
`phone_former` differs by language. So dropping the other 79 languages buys nothing in the acoustic stack;
the savings come from general redundancy. Phoneme and language rows are 0.25 M in total, so I kept all of
them (no risk for a rare Farsi phoneme in the test set).

**3. Whole layers cannot be dropped, except in the Mimi transformer.**
`temp_former` without layers 3, 6, 9: CER 104 %. `phone_former` without 1, 3: CER 89 %. But `mimi_tr`
without layers 2, 3 is free (1.76 / 0.911), without 2 to 5 costs little (2.08 / 0.902), and with only layers
0 and 7 left it still speaks (2.01 / 0.867). Its layers have layer scales and act as small corrections.

**4. Where intelligibility lives: `temp_former` MLPs (and the last two `phone_former` layers).**
Single-part measurements (CER / similarity), fraction is share of MLP units KEPT:

| cut | result | | cut | result |
|---|---|---|---|---|
| temp all layers 50 % | 3.92 / 0.898 | | phone all 50 % | 1.79 / 0.912 |
| temp 0-3 at 50 % | 1.47 / 0.909 | | phone all 25 % | 3.36 / 0.908 |
| temp 4-7 at 50 % | 1.86 / 0.913 | | phone all 12.5 % | 21.4 / 0.900 |
| temp 8-11 at 50 % | 2.40 / 0.900 | | phone 0,1 at 12.5 % | 2.28 / 0.912 |
| temp 0-3 at 25 % | 1.89 / 0.889 | | phone 2,3 at 12.5 % | 1.74 / 0.912 |
| temp 4-7 at 25 % | 3.26 / 0.911 | | phone 4,5 at 12.5 % | 8.79 / 0.908 |
| temp 8-11 at 25 % | 34.5 / 0.722 | | phone 1024,1024,512,512,2560,2560 | 2.20 / 0.911 |
| temp 0,1 at 12.5 % | 1.30 / 0.899 | | | |
| temp 2,3 at 12.5 % | 1.86 / 0.885 | | | |
| temp 4,5 at 12.5 % | 2.84 / 0.899 | | | |
| temp 6,7 at 12.5 % | 1.76 / 0.913 | | | |
| temp 8,9 at 25 % | 1.62 / 0.904 | | | |
| temp 10,11 at 25 % | 2.13 / 0.883 | | | |

`temp_former` layers 6 and 7 and `phone_former` layers 2 and 3 are nearly idle in their MLPs.
`phone_former` layers 4 and 5 are the critical text layers.

**5. Damage is strongly super-additive: single-part results do not add up.**
Each pair of late temp layers at 25 % is fine alone; all four together give CER 34 %. A temp recipe made only
of cuts that were each harmless alone (`m38`, 31 % of units kept) gave CER 143 %; a milder one (`m39`, 46 %
kept, late layers at 75 %) gave 18 %, worse than plain uniform 50 % (3.9 %). Uniform 50 % plus layers 6, 7
at 12.5 % gave 4.36 / 0.888. `temp_former` has a cliff at about half of its MLP units, and a flat
allocation was as good as anything I designed. Moving units from early to late layers at equal size did
not help (`m50`: 9.6 % vs 8.5 %).

**6. Where the voice lives: palette trunk, `dep_former`, Mimi transformer.** These cuts leave CER alone and
cost speaker similarity, at a steep price per parameter:

| cut | result | saved |
|---|---|---|
| trunk all 75 % | 1.49 / 0.895 | 9.4 M |
| trunk all 50 % | 1.57 / 0.864 | 18.9 M |
| trunk.0 / .1 / .2 alone at 25 % | 0.897 / 0.874 / 0.873 similarity | 9.4 M each |
| dep all 75 % | 1.69 / 0.894 | 6.3 M |
| dep all 50 % | 2.01 / 0.868 | 12.6 M |
| dep.0 alone at 25 % | 1.22 / 0.873 | 9.4 M |
| mimi MLPs 50 % / 25 % | 0.904 / 0.898 similarity | 8.4 / 12.6 M |

Trunk layer 0 is the most tolerant of the three. `dep_former` is the most expensive part to touch.

**7. The energy statistic misleads when it is concentrated.** Giving each `phone_former` layer the number of
units that holds 90 % of its error energy (8 units in layer 0, 418 in layer 5) gave CER 16 %; the same total
spread evenly is fine. A few units with huge variance dominate the sum and hide the many that matter. I use
the statistic only to rank units inside a layer, never to set a layer's budget.

**8. Why 0.33 and 0.25 cannot work by removal alone.** With every MLP unit gone, 64 components and 2 Mimi
layers, the model still has 107.9 M parameters (0.216): attention, embeddings, the Mimi convolutions and the
detail-code head. The 0.34 limit leaves room for 20,200 MLP units out of 94,000 (21 %), the 0.26 limit for
7,200 (8 %). The smallest model that still spoke (0.51) kept about 46,000. `temp_former` alone dies near
31 % of its units.

## The recipes (in `cuts.json`, built by `build_cuts.py`)

- **0.75**: 253 components (count >= 5); `phone_former` MLPs at 50 %; `temp_former` layers 6, 7 at 50 %;
  `mimi_tr` layers 2, 3 dropped. Only cuts that measured as free. I kept 253 rather than 128 components
  because the size limit allowed it and it leaves more room for sounds the practice set did not contain.
- **0.50**: 64 components; `phone_former` 1024, 1024, 256, 256, 2560, 2560; `temp_former` 2048 everywhere
  except 384 in layers 6, 7; trunk layer 0 at 512; `mimi_tr` layers 2 to 5 dropped and the other four at
  50 %; `dep_former` untouched. Best of four measured variants (8.47 / 0.840, 8.16 / 0.830, 9.60 / 0.836,
  11.44 / 0.832); the differences are within noise.
- **0.33 / 0.25**: the same shape scaled down to fit (also `dep_former` and all trunk layers cut, `mimi_tr`
  reduced to layers 0 and 7). Measured once each, both dead. I did not spend calls tuning dead models.

## Predictions

Practice numbers are measured. For the unseen test sentences I expect the same picture; the gap to the full
model's own test numbers is what matters.

| fraction | practice CER | practice sim | test CER (predicted) | test sim (predicted) | passes on test? |
|---|---|---|---|---|---|
| 0.75 | 1.54 % | 0.916 | within 0.5 point of the full model | within 0.01 of the full model | yes |
| 0.50 | 8.47 % | 0.840 | 6 to 11 points above the full model | 0.06 to 0.09 below | no |
| 0.33 | 297 % | 0.225 | above 100 % | below 0.35 | no |
| 0.25 | 251 % | 0.160 | above 100 % | below 0.35 | no |

Caveats: run-to-run differences between equivalent recipes were about 0.3 to 0.5 CER points and 0.005
similarity, so small differences in the tables above are not meaningful. The 0.50 recipe was picked as the
best of four on practice, so its test CER is more likely to land a little above 8.5 % than below. Component
and unit choices were made from practice statistics; the 0.75 recipe has the most slack against that.

## Lessons for a repair stage with a little training

1. **Repair `temp_former` MLPs first.** They hold 151 M parameters, they are what breaks intelligibility,
   and their damage compounds across layers. Start from uniform 50 % (CER 3.9 % alone); late layers 8 to 11
   are the fragile ones, layers 6, 7 can start at 12.5 %.
2. **Then `phone_former` layers 4 and 5**, the only fragile text layers. Layers 2, 3 need almost nothing.
3. **Then the voice path**: trunk layers 1, 2 and `dep_former` (especially layer 1). They cost similarity
   only, so a speaker-similarity or feature-matching loss against the full model should fix them cheaply.
4. **Do not spend repair on the palette components or Mimi layers 2 to 5**: they go for free.
5. For 0.33 and below, MLP units are not enough: 108 M is untouchable by unit removal. A repair stage must
   also remove attention (key/value groups, heads, or whole layers with retraining) or shrink the width.
   Layer dropping without training is fatal in `temp_former` and `phone_former`, so those need training
   from the start.
6. Because damage is super-additive, a repair stage should cut and repair in steps rather than cutting to
   the target at once: every recipe that jumped straight to a small size collapsed.
7. Not tested here (no calls spent): removing attention heads or key/value groups, `mog_rank` dimensions,
   fewer than 64 components alone.
