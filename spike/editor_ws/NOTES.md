# NOTES: Persian-digit head written by hand into the English MNIST CNN

## Result summary
- English accuracy on `mnist_sample`: base **98.90%**, edited **98.90%**. The English logits are
  identical up to float noise (max diff 7e-6), because no existing weight was changed. New units
  get zero weight into every old unit, and `fc2.weight` gets zero columns for the new fc1 units.
- `forward(..., return_all=True)["persian_logits"]` has shape (N, 10).
- New shapes: conv1 16->17, conv2 32->40 (input channels 16->17), fc1 128->329 (inputs 800->1000),
  fc2 10x329, persian.W 10x329, persian.b 10.
- On my own drawn Persian digits (drawn from `persian_digits.md`, so not independent):
  89-91% (`check_drawn.py`, seeds 7 and 11), 85-90% across pen thicknesses (`compare_versions.py`),
  and 72.5% on a harder set with wobble, strong slant and squeeze (`stress_test.py`).
- **My expected accuracy on real Persian handwriting is about 45-65%, with 55% my best guess.**
  See the last section for why.

## What the existing network does (probing: `probe_units.py`, output in `probe_units_out.txt`)
- The conv1 filters are mixed edge and blob detectors, not clean oriented filters. The conv2
  channels are polysemantic. For example ch14 prefers horizontal strokes and rings, ch19 top and
  bottom bars, ch13/16/20 '/' strokes, and ch5/18/31 '\' strokes plus rings. ch7, ch15 and ch25 are
  "filled blob" detectors: a solid disc drives them to 4-5x their MNIST mean.
- The fc1 units are also mixed. A few are readable: u0 and u4 fire on a loop at the top (and vote
  9), u1 on a top-right hook or 7-like bar (votes 1 and 7), u3 on vertical and '/' strokes. 32 of
  the 128 units are dead on MNIST.
- What the English head says about my Persian drawings is useful in itself:
  ۱→1, ۹→9, ۶→7, ۵→0, ۰→0 (also 8 and 9), ۷→4, ۸→4, ۲/۳→5 or 7, ۴→9 or 5.
  So the network already tells apart "loop on a stem" (E9), "single straight stroke" (E1),
  "top bar plus descender" (E7) and "closed ring" (E0). It cannot tell V from Λ (both 4),
  blob from ring (both 0), or ۲ from ۳.
- Existing units I reused, after checking them on separate primitives (`find_units_4v9.py`):
  **u17** fires on a drawn zigzag (2.8) and on a backwards 3 (2.0), on MNIST 3s, and about 0 on a
  closed loop on a stem. **u50** fires on zigzag and backwards 3 (2.6/2.3), exactly 0 on closed
  loops, and also on MNIST 5/6/3 and on the ۲/۳ hooks. Caveat I found: both also fire on *thick*
  straight strokes (a thick ۱), so I subtract English-1 evidence from ۴ to compensate.

## What the network lacks, and the units I built
The base features cannot separate the main Persian confusions (blob vs ring, V vs Λ, which side
the hook is on, ۴ vs ۹). So I added a small, readable pathway by hand (`edit.py`):
- **conv1 +1 channel, INK**: a centre tap of 1 with bias 0, so it copies the pixel.
- **conv2 +8 channels**, reading only INK (a 13x13 pool1 map, where each cell is the max over 2x2 px):
  - INK: centre tap, giving a coarse "ink here?" map.
  - VERT and HORZ: centre column (row) +1, side columns (rows) -0.5, bias -0.5.
  - DIAG/ and DIAG\: +1 on the diagonal, -1 on the opposite corners, -0.25 elsewhere, bias -1.
  - SOLID: all nine taps +1, bias -7.5. It fires only where a 6x6 px area is entirely inked.
  - CUP (small U/V) and PEAK (small Λ): 3x3 hollow-shape kernels.
- **fc1 +200 copy units**: one per (new channel, pool2 cell), each a one-hot row with bias 0.
  Each unit reads as "feature X at grid cell (r, c)" on a 5x5 grid. Row 0 is the top of the digit;
  cells are about 4 px apart.
- **fc1 +1 concept unit, BLOB** = relu(sum of SOLID over all cells - 4). It means "a large filled
  area", not just a few spots where a thick stroke fills a 6x6 window.

## How each Persian class is scored (`TEMPL`, `CONCEPTS`, `UNIT_TERMS`, `ENGLISH_TERMS` in edit.py)
Each class has hand-typed 5x5 ASCII grids per channel. The symbols mean: `+` +1 (feature expected
here), `-` -1 (must not be here), `~` -0.5, `o` +0.5, `*` +2, `=` -2. I wrote these from the text
descriptions, reasoning about where each stroke lands after the 20 px rescale and centre-of-mass
shift. I did not copy them from drawing statistics.
- **۰**: BLOB x3, and no template. It is the only class that produces a large filled area.
- **۱**: INK only in the middle column (the outer columns are penalised), VERT down the middle
  column, every non-vertical orientation penalised, plus 0.5 x E1.
- **۲**: stem in column 2 from row 1 down; ink and '/' (the rising tip) at the top-right; CUP at
  the top-right; no ink at the lower right; '\' penalised on the left (the left side is a stem,
  not a V arm).
- **۳**: like ۲, but the top band is wide: ink across columns 1-4 in rows 0-1, HORZ there, and CUP
  and PEAK (two teeth) at the top. The stem is pushed to column 1, because the wide top pulls the
  centre of mass right. '\' is penalised on the left.
- **۴**: ink and HORZ at the top-left (the zigzag); no vertical stroke in the top half, especially
  on the right (unlike the stem of ۹); a vertical tail in the lower half, right of centre. Added
  to that: +1.5 x u17 and +1.0 x u50 (bends without a loop), +0.3 x E5, -0.3 x E9 (penalising a
  closed loop), -0.3 x E1, and bias +1.
- **۵**: a closed loop over the full height. The pointed top is at the centre, the round bottom
  spans the centre columns (HORZ at the bottom), the sides carry weak VERT, and the middle cells
  are empty. SOLID and CUP are penalised. Plus 0.5 x E0.
- **۶**: the arm across the top-left (HORZ), the stem on the right (VERT in column 3), and nothing
  between the curl and the stem below the arm. That gap is what separates it from ۹. Plus 0.5 x E7.
- **۷ (V)**: ink in both top corners, none at the top centre, the point at the bottom centre,
  nothing in the bottom corners; '\' on the left and '/' on the right; CUP at the bottom.
- **۸ (Λ)**: the mirror image of ۷: the point at the top centre, ink in the bottom corners, the
  bottom centre empty, '/' left, '\' right, PEAK at the top.
- **۹**: a compact ink loop at the top, a stem down the right-centre, weak VERT on both loop
  sides, plus 0.5 x E9.

## What I drew (`persian_draw.py`, `tools.py`; images `viz_*.png`)
I drew each class from the description with PIL polylines and Bezier curves, 2-4 stroke variants
each, random slant, rotation, width and pen thickness, then applied MNIST-style preprocessing (bbox
to 20 px, paste into 28x28, shift the centre of mass). The variants:
- ۰: dot, tiny ring, diamond, dab.
- ۲: smooth cup, round cup, angular tooth.
- ۳: smooth and angular teeth.
- ۴: backwards-3 top plus tail, zigzag plus tail, Arabic-style ٤.
- ۵: teardrop, upside-down heart.
- ۶: curled arm, straight mirrored 7.
- ۷/۸: straight and curved.
- ۹: closed loop, nearly closed loop.

I looked at the renders (`viz_persian_drawn.png`, `viz_stress.png`, `viz_zero_rings.png`,
`viz_d4.png`) to check they match the descriptions. The drawings were used only to look at shapes,
to probe units, and to check the rules. No weight is a drawing statistic.

## Process and honesty notes
- The rules were set by hand. I did revise them several times by reasoning after looking at
  confusion matrices and per-channel contributions (`explain.py`) on my drawings. Each revision
  was one deliberate change with a stated reason; there was no automatic search. The main ones:
  - Penalise '\' on the left for ۲ and ۳.
  - Replace a linear SOLID term with the thresholded BLOB unit, so thick ۵s stop going to ۰.
  - Weaken VERT and add bottom HORZ for ۵, because steep Λ arms were scoring as loop sides.
  - Add u17 and u50 to ۴ after naming them with primitives, then -E1 for ۴ once I found those
    units also fire on thick strokes.
  - Bias +1 for ۴.
  These revisions still risk overfitting to my own drawings, which share the description's
  assumptions.
- I tried two alternatives and rejected them:
  - `edit_v2_edges.py`: Sobel-edge orientation channels, which do not depend on thickness in
    principle. In practice the opponent channels were too sparse (HORZ almost never fired on the
    short curved hooks) and drawn accuracy fell to 73-81%.
  - Zero-mean templates and a lower INK weight: both worse.
  - A LOOP_SIDES concept (vertical strokes on both sides): it also fired on ۶ and V, so I
    removed it.
- `edit_v1_inkonly.py` is an intermediate snapshot before the BLOB unit and the u17/u50 terms.
  `features.py` and `viz_features.py` are the first 6-channel version, kept for the record.

## What I could not do / known weaknesses
- **۲ vs ۳**: the second tooth is about 4 px, finer than the 4 px pool2 grid. CUP and PEAK fire
  only weakly on such small teeth, and thick pens close the cups. The decision rests mostly on
  top-band width and stem position. Drawn accuracy is about 70-75% for each, and it is the main
  residual confusion.
- **۴**: the zigzag is too fine for the grid, so I lean on u17, u50 and E5-E9. Drawn accuracy is
  about 70%. If real ۴s look different from the description (it is a draft), this class may
  collapse into ۳ or ۹.
- **۰ drawn as a thin ring**: when the ring is so thin that it scales up to a thin loop, it goes to
  ۵, and honestly it looks like one.
- **Positions are absolute on a coarse grid**: unusual widths or strong slants shift strokes
  between cells (stress test: 72.5%).
- Side effect: on English MNIST the Persian head maps 1→۱, 9→۹, 0→۵ and 7→۶, which makes sense,
  but it maps 3, 5, 6 and 8 to ۴. That shows the ۴ evidence (u17, u50, E5) partly means "has
  bends and no closed loop at the top".

## Expected accuracy on real Persian digits
About **55%** (plausible range 45-65%):
- Fairly reliable: ۰ (blob), ۱, ۵, ۷, ۸, ۹.
- Weak: ۲ and ۳ (confused with each other), ۴, and possibly ۶.
- Main risks: the stroke descriptions are a draft, real stroke thickness after rescaling may
  differ from my drawings, and the grid is coarse.

## Files I wrote (all in this folder)
- `edit.py`: the deliverable, with `edit(weights)`. Running it prints English accuracy and shapes.
- `tools.py`: preprocessing, drawing and grid-saving helpers.
- `persian_draw.py`: Persian digit sketches from the descriptions.
- `probe_units.py` (output in `probe_units_out.txt`): dissection of conv2 channels and fc1 units
  with primitives and MNIST.
- `viz_features.py` and `features.py`: maps of the first version of the hand-built channels.
- `region_stats.py`: region sums of the channels per drawn class.
- `check_drawn.py`, `compare_versions.py`, `stress_test.py`: checks on drawn digits.
- `explain.py`: per-channel contribution to two class logits.
- `find_units_4v9.py`: the search for, and naming of, u17 and u50.
- `edit_v1_inkonly.py`, `edit_v2_edges.py`: earlier and rejected versions.
- `viz_*.png`: renders.
