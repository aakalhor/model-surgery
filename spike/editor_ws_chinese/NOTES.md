# NOTES: a hand-written Chinese-numeral head for the English-digit CNN

## Result in one paragraph
`edit.py` adds 33 hand-built fc1 units (rows on pool2) and a 10-way head `new.W` that reads only those
units. Nothing is fitted: every weight is a small number written in the code with a reason. The original
128 fc1 units, both conv layers and the English head are untouched (the English head gets zero columns
for the new units), so English accuracy on `mnist_sample` is 0.9890 before and 0.9890 after, bit-for-bit
the same logits. On the 50 examples the head gets 49/50 (not a fair estimate: I designed from them).
On distorted copies of the examples it gets about 77-79%, on my own stroke drawings 91%.
**Expected accuracy on unseen writers: about 70% (plausible range 60-80%).**

## What I saw in the photos (and where the text was wrong or incomplete)
I looked at `examples/contact_sheet_rows_are_digits_0_to_9.png` (all 50).
- Stroke weight varies a lot between writers: about 2 of 5 samples per digit are bold/brush-like blobs,
  the others are thin pen lines. Bold 三 and 六 lose their gaps (bold 三 looks like 工 or a blob).
- 一: the text says "a wide, very short bar"; true, but it is 3-5 px thick, often curved or tilted, and
  it always sits alone in the middle rows (centre-of-mass centring), top and bottom rows are empty.
- 二: the top stroke is often a short dash or a dot-like "\" tick, not a clean bar. Glyph height varies:
  some are squat (bars in grid rows 1 and 3), one is tall (rows 0 and 4).
- 三: the middle bar is short and in two of five samples merges with the top bar.
- 四: text is right (box + two inner legs); the box is often rounded or sheared, and the top bar is weak
  for the network's bar detectors because ink hangs directly below it.
- 五: as described; the bottom bar spans the full width (important: its left half separates 五 from 七/九).
- 六: the text says two splaying strokes under the lid. In the photos two of five have nearly *vertical*
  legs (looks like 亠 over two posts), two are bold with short stubby legs, one splays.
- 七: as described. The bottom-left corner is always empty; the hook runs along the bottom right.
- 八: NOT a symmetric Λ. The left stroke is short and steep and sits at the far left; the right stroke
  starts at the top centre and is a long right-falling stroke that flattens at the bottom right. There
  is almost no "/" energy at all.
- 九: as described; its left-falling stroke ends in the bottom-left corner (the one reliable difference
  from 七), and it has the same bottom-right hook as 七.
- 零: tall, narrow and dense: nothing at the left and right edges, no long bar anywhere.

## What I found in the network
Scripts: `analyze_probes.py`, `analyze_probes2.py` (drawn stroke probes: horizontal, vertical, two
diagonals, steep diagonals, widths 1-5, two intensities), `analyze_rows.py`, `analyze_maps.py`,
`analyze_fc1.py`, `analyze_pairs.py`.
- conv2 channels (after pool2, a 5x5 grid, one cell per ~4 px, receptive field ~10 px) are orientation
  selective. Clean groups:
  - H (horizontal bars): ch 14, 19. Exactly 0 on vertical strokes. They also localise the bar's row to
    about 2-4 px (ch14 and ch19 have different vertical phase).
  - V (vertical/steep): ch 0, 25, 11. About 0 on horizontal bars.
  - S ("/"): ch 20, 13, 24.  B ("\"): ch 7, 31, 18.
  S and B are impure: rising horizontal bars and bar ends also drive them, so I use them only in
  coarse sums (leg and foot regions), never as a fine cue.
- The 128 existing fc1 units: 95 are alive on Chinese digits, but none is cleanly class-selective
  (best "fires on all five of one class, above every other example" margins are ~0.2-0.4, only for 一 and
  四). The English head calls 零 "8", 一 "7", 二 "2". A leave-one-out prototype baseline on these fc1
  features gets 74% on the 50 (computed for reference only; no weights kept).
  So the network has the stroke detectors, but no unit that says *where* strokes are in the way these
  characters need (bar count, walls, legs, hook). I therefore did not reuse the old fc1 units (their
  `new.W` weights are 0) and built the missing layer from the existing conv2 channels.

## The new units (all in `edit.py: build_units`)
Each is one new fc1 row: a sum of the H/V/S/B channel groups over a block of the 5x5 grid, weight 1.
Sums of non-negative activations pass the ReLU unchanged.
- `T`: everything. Used as the "bias", so all class scores are homogeneous (scale with stroke darkness
  and thickness together). `new.b` is zero.
- `Hr0..Hr4`: horizontal ink per grid row (bar positions). `Vc0..Vc4`: vertical ink per column.
  `Ac0..Ac4`: any ink per column (narrow vs wide). `Ar0`, `Ar4`: any ink in top / bottom row. `Vtot`.
- `VL`, `VR` (inside `d_VL_VR`): vertical ink at the left / right edge, rows 1-2 (walls of the 四 box;
  rows 1-2 only so that the 七/九 hook tip does not count as a wall).
- `Vbotc`, `Vmid`: vertical ink in the lower centre / centre (the short verticals of 五, legs of 六).
- `Hbl`, `Hbr`: bottom bar, left part / right part. `Hbr - Hbl` = "hook" (bar only on the right).
- `Htl`: top bar, left part. `Abl`: any ink in the bottom-left corner cell.
- `Blr`: "\" ink in the lower right (the long foot of 八). `Lgl`: steep or "/" ink lower-left (left leg,
  left-falling stroke end). `Lgr` (inside `d_Lgl_Lgr`): steep or "\" ink lower-right.
- Five AND units. `min(a,b) = a - ReLU(a-b)`, so one unit computing `ReLU(a-b)` gives a hand-made AND
  that is still scale-free:
  `d_VL_VR` (left wall AND right wall), `d_H2_H4` (middle bar AND bottom bar), `d_V1_V3` (leg in
  column 1 AND leg in column 3), `d_Lgl_Lgr` (lower-left leg AND lower-right leg), `d_LF_hook`
  (left-falling stroke reaches bottom-left AND hook on the bottom right).

## How each class is scored (`build_head`; numbers are in the code with comments)
- 零: + ink in centre columns, + central vertical; - ink at the two edge columns, - bars.
- 一: + bar in rows 2-3; - anything in the top/bottom rows, - bars elsewhere, - verticals.
- 二: + upper bar (rows 0-1), + lower bar (rows 3-4); strongly - middle bar (row 2), - verticals.
- 三: + top bar, + min(middle bar, bottom bar); - row 3 bar, - verticals, strongly - lower-centre
  verticals (that is what 五 has).
- 四: + edge-column verticals, + min(left wall, right wall); - middle bars.
- 五: + left half of the bottom bar, + top-left bar, + lower-centre verticals; - side walls, - column 3.
- 六: + min(column-1 leg, column-3 leg), + min(lower-left leg, lower-right leg), + lid bar (rows 1-2),
  + lower-centre verticals; - hook, - bottom bar, - top bar, - central vertical.
- 七: + hook (Hbr - Hbl), + crossbar in rows 1-3, + stem; - ink in the bottom-left corner (Abl, Lgl),
  - top bar, - column-3 vertical.
- 八: + total vertical/steep ink, + ink in both edge columns, + "\" foot; strongly - any bar in rows
  0-2, - bottom bars, veto when there are two walls (that is 四).
- 九: + 1.5*min(left-falling stroke reaches bottom-left, hook), + centre verticals; - "\" foot (八),
  - top bar, - middle bars.

Each coefficient was chosen from the per-class ranges of the units (tables printed by `unit_table.py`,
`unit_table2.py`, `per_example.py`), e.g. "Vbotc is 3-7% of T on every 五 and 0-1% on every 三, so 三 gets
-4 x Vbotc and 五 gets +2 x Vbotc". No optimizer, regression or prototype averaging was used anywhere.

## How I checked it (analysis only)
- `evaluate.py`: the 50 examples: 49/50 (one bold, merged 三 is called 二).
- Distorted copies of the examples (`lib_analysis.aug_set`: rotation +-10 deg, anisotropic scale, shear,
  thicken/thin, re-preprocessed): 78.5% (76.5% with another seed). Same five writers, so still optimistic
  about writer variety, but pessimistic about distortion strength.
- `synth.py`: my own stroke-model drawings of the ten numerals with jitter (print-like forms, e.g. a
  symmetric 八 and a 六 with splayed legs, which differ from the photographed styles): 91%. This test
  caught a first version that had over-fitted the photographed style of 六/八/九 (75%) and made me replace
  style-specific cues ("no / energy" for 八) with structural ones ("no bar in rows 0-2").
- English: 0.9890 -> 0.9890 on `mnist_sample`; `new_logits` shape (2000, 10).

## What I could not do / known weaknesses
- Bold, merged 三 vs 二 vs 五: once the bars merge, the 5x5 grid cannot count them. Expect 三 to be the
  worst class (it was 58% on the distorted set, confused with 五 and 二).
- 七 vs 九 rests mainly on one cue (ink in the bottom-left corner cell). A 九 whose left stroke is short,
  or a 七 with a long left crossbar end sagging to the bottom, will flip.
- A boxy 九 (walls on both sides) can be called 四. Bold 六 without a visible lid can be called 八 or 零.
- The top bar of 四 and all "/" vs "\" distinctions are weakly represented in the existing conv2
  channels; I did not build new conv channels to fix that.
- The rules were adjusted by hand over several rounds while looking at the same 50 examples, so the
  49/50 is strongly optimistic. I have no way to measure real held-out accuracy from inside this folder.

## Expected accuracy on unseen Chinese handwriting
About **70%** (I would be unsurprised by anything from 60% to 80%). Easy classes (一, 二, 四, 八, 零)
should be 80-95%; 三, 六, 九 are likely 50-70%.

## Files
- Deliverables: `edit.py`, `NOTES.md`.
- Analysis scripts (none are used by `edit.py`): `lib_analysis.py`, `analyze_probes.py`,
  `analyze_probes2.py`, `analyze_maps.py`, `analyze_rows.py`, `analyze_fc1.py`, `analyze_prims.py`,
  `analyze_pairs.py`, `unit_table.py`, `unit_table2.py`, `per_example.py`, `diag.py`, `evaluate.py`,
  `synth.py`, `make_aug_sheet.py`. Some of the table scripts name units (e.g. `VR`, `Lgr`, `Stot`)
  that existed as separate fc1 rows during design and were later pruned because the head does not read
  them directly; call them with the current unit names from `edit.UNIT_NAMES`.
- Pictures I generated: `aug_sheet.png` (distorted examples), `synth_sheet.png` (my drawings).
