# NOTES: hand-written Persian-digit head (editor_ws_img5)

Result: `edit.py` adds `persian.W` (10 x 129), `persian.b`, and ONE new fc1 unit (index 128).
English accuracy on `mnist_sample`: 0.9890 before, 0.9890 after (no existing weight changed; fc2 gets a zero column).
`persian_logits` shape (N, 10). Accuracy on the 50 photos: 49/50 (not a fair estimate, I designed from them).
On my own synthetic drawings (`synth.py`, never used for fitting): about 0.94-0.96.

## 1. What the photos show (and where the text is wrong or incomplete)
- 0: after preprocessing it is a FAT ring or an almost filled blob (hole from large to a single pixel). Matches the text.
- 1: bare stroke, usually leaning "\" (top-left to bottom-right). English 1s lean "/".
- 2: a "Y": the stem top is the left arm, one cup to the upper right; stem goes straight down or down-right. Matches the text.
- 3: stem on the LEFT, a "w" (two cups, three prongs) to its upper right. One example is broken into detached pieces.
- 4: **text is wrong about direction.** The two arms form a "<" that opens to the RIGHT, attached to a stem on the left
  that hangs down at the lower left. 1 of 5 is the Arabic variant (a zigzag with a flat base, looks like a mirrored 3 on a foot).
- 5: thin-stroked heart / rounded triangle: apex on top (sometimes poking out), wide flat bottom with a small dent. Wider than tall.
- 6: **text is mostly wrong.** 4 of 5 look like an English "4"/"y": a small cup at the top-left and a long stroke leaning "/"
  from top-right to bottom-left. Only 1 of 5 is the described "mirrored 7" form.
- 7: "V". 8: "Λ" (one with a much longer right leg). Match the text.
- 9: loop at top-left, stem going down to the RIGHT ("\" lean), unlike the usual English 9.
- Stroke thickness varies a lot (thin 2 px to very fat), which matters: several fc1 units respond to ink mass.

## 2. What I found in the network
- 32 of the 128 fc1 units are dead on MNIST (never fire); 96 are live. I did not reuse dead rows, I appended a new row.
- The English head already reads Persian 0 -> "0", 1 -> "1", 9 -> "9" correctly, and confuses the rest
  (5 -> "0", 7 and 8 -> "4", 6 -> "4", 2 -> "8", 3 -> "5/8", 4 -> "6/5/8"). So the features exist but the read-out is wrong.
- fc1 units, by response on the 5 photos per class, on my drawings (both agree closely) and MNIST class means:
  - round mass / fat blob: 86, 109, 77, 57, 99, 59 (English 0); 20, 29, 61 fire for any closed round shape (0 and 5).
  - thin closed loop with flat bottom: 22, 113, 15, 104, 76, 8, 25 (prefer 5 over 0). Unit 30 is on for everything EXCEPT 5.
  - bare stroke: 68 (the English "1" unit, fires only on Persian 1), 17, 3, 71, 73, 119, 27, 125.
  - stem + something branching at the top: 35, 102, 94, 44, 53, 70, 14 (on for 2, 3, 4, 6, 7; off for 0, 1, 5).
  - prefer 2 over 3/4: 12, 82, 50, 23, 114, 55. Prefer 3/4 (heavy or wide top) over 2: 86, 107, 48, 110, 28, 72.
  - prefer 4 over 3: 16, 58, 61, 65, 101, 111 (none of them clean). Nothing in the network is specific to 3.
  - "/" stroke with a left part: 60, 40, 25, 63, 67, 0, 105, 88 (6 and 9; 40/60/25 are exactly 0 on 2, 3, 4).
  - closed loop with tail: 9, 59, 113, 97, 79, 55, 115, 116 (9 over 6). Units 70, 3, 46, 28 are on for 6 and 7 but ~0 for 9.
  - V: 10, 21 (also 3, 22, 46). Λ: 111 (almost exclusive), 16, 36, 124, 83, 10. Unit 112 is on for everything except Λ.
- pool2 channels are only loosely orientation tuned (horizontal: 14, 19, 22; "/": 13, 20, 23, 24, 17; vertical: 11, 0, 3, 25;
  "\": 7, 31, 18, 29, weak, the network rarely saw "\" in MNIST). Composite orientation maps were too noisy to build on.
  The SUM of all 32 pool2 channels is a clean 5x5 "ink occupancy" map (about 1 on blank, 15-30 where a stroke passes).
- conv1: channels 15, 5, 7 are ink detectors; most others are edge detectors. Not modified.

## 3. How each class row was designed (all in `edit.py`, integer weights with comments)
Each row = positive weights on units that the class turns on, negative weights on units that its confusable
neighbours turn on. Weights are +-1, +-2 (a few +-3/4) chosen by me from the tables above; I checked each row by
hand arithmetic on class means first, then looked at the confusion on the photos and on my drawings and changed
individual weights for a stated reason (e.g. "thick 2 fires the heavy-top units, so add 23/114 for 2 and against 3").
- 0: fat-blob units up; thin-stroke unit 13, thin-loop units and stem units down.
- 1: unit 68 (+4) and bare-stroke units; all branch/loop units down.
- 2: stem+branch units and the "2 over 3/4" units up; heavy-top (3, 4), "/"-family (6, 9), V, bare-stroke units and unit 128 down.
- 3: heavy/wide-top units + generic stem+branch units up; the 4 units, the 2 units, 128 and others down. Weakest row.
- 4: new unit 128 (+3), 16, 58, 23 and the other "4 over 3" units up; 94, loops/blobs, 6/9 units down.
- 5: thin-loop/flat-bottom units up; fat-blob units, unit 30, stem units down.
- 6: "/"-family units up; closed-loop (9) units, V units, 2/3/4 units down.
- 7: V units and open-top units up; 88, 75, 115, 116 (need a stem or loop) and the Λ units down.
- 8: Λ units up; 112 and the V/open-top units down.
- 9: closed-loop-with-tail units up; 70, 28, 3, 46 (6/7/2 units) and round-blob unit 20 down.
- Bias: +3 for classes 1 and 3 only (their rows have fewer strong positives), all others 0.

## 4. New unit
- fc1 unit 128, "stem hangs at the lower left, lower right empty": relu(0.25 * (INK[4,1] + INK[3,1] - INK[4,3] - 0.5*INK[4,4] - 12)),
  where INK is the sum of all 32 pool2 channels at that 5x5 cell. Reason: the Persian 4's arms stick out to the right,
  so after centre-of-mass centring its stem sits in column 1, while the stems of 2/3/6/9 end in the lower middle/right.
  It fires on 3 of the 5 photos of 4 (not on the Arabic variant, not on the one whose stem slants right), on 8, and on some 5s,
  and is 0 on all photos of 1, 2, 3, 9. Used +3 for 4, -2 for 2 and 3. English head gets zero weight for it.
- I tried to design a "two cups" detector for 3 (conv2-level cup detector, or top-region orientation energy) and gave up:
  at pool1/pool2 resolution the 3-4 px gaps between the prongs are blurred, and top-region channel sums differ by under 2x.

## 5. What I could not do / known weaknesses
- 3 is the weakest class: no feature is specific to it. One photo (broken strokes) is still read as 4, and other 3s win by
  small margins. Thick-pen 2s are close to 3 (one photo wins by 1-5 points).
- Variants: Arabic-style 4 and mirrored-7-style 6 are handled only by one example each (both currently correct, small margins).
- 1 vs 2 with heavily slanted or thick 1s (about 6-9% of my synthetic 1s go to 2).
- Margins on the photos (own score minus best other): min/median 0: 28/36, 1: 13/18, 2: 1/43, 3: -19/7, 4: 8/27, 5: 12/45,
  6: 3/36, 7: 20/46, 8: 15/41, 9: 18/32.

## 6. Expected accuracy on unseen Persian handwriting
About 80% (I would be unsurprised by anything from 72% to 88%). Expect 0, 1, 5, 7, 8, 9 around 90%+,
2, 4, 6 around 75-85%, and 3 around 55-70%. The 98% on the 50 photos and ~95% on my drawings are optimistic:
weights were chosen while looking at the photos, and the drawings are my own idealisation of them.

## 7. Compliance
- No fitting: no least squares, regression, gradient descent, perceptron or any optimiser; no mean activations used as weights.
  Class means / per-example activations were printed only to decide by hand which unit gets which small integer.
- `edit.py` loads no images and no npz of examples; all numbers are literals in the file.
- Nothing outside this folder was read, listed or opened.

## 8. Scripts (all in this folder)
- `an1.py` base accuracy, English logits on the 50 photos, dead units.
- `an2.py` per-unit table: Persian class mean/min and MNIST class means.
- `an3_sheet.py` enlarged contact sheets (`examples/big_*.png`).
- `synth.py` my hand-specified stroke drawings of the ten digits (validation only), `synth_sheet.png`.
- `an4.py` unit responses: photos vs synthetic. `an7.py` per-example unit values for chosen classes/units.
- `an5_probe.py` pool2 channels vs oriented line probes. `an6_maps.py` orientation composites as 5x5 maps.
- `an8_conv1.py` conv1 filters and probes. `an9_ink.py` ink-occupancy maps. `an10_top.py` per-channel region sums.
- `an11_contrib.py` per-term contributions of one head row. `check.py`, `check2.py` evaluation of the edited network.
