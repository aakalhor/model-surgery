# Notes: hand-written Devanagari head

## Result
- English accuracy on `mnist_sample`: 98.90% before, 98.90% after (English logits are bit-identical; the one new
  fc1 unit has zero weight in `fc2`).
- `new_logits` shape (N, 10); `new.W` is 10 x 129 (128 old fc1 units + 1 new unit), `new.b` is all zero.
- 50 examples: 49/50 (the miss is 8-example-2, read as 0). Not a fair estimate: I designed from these.
- Jittered copies of the examples (rotation +-12 deg, shear, aspect, stroke thickness; `aug.py`): 88-91%.
- **Expected on unseen writers: about 65-75%.** Strong classes 1, 7, 0, 3; weak classes 8 (often read as 6), 4, 2, 5.

## What the photos show (and where the text draft is wrong)
- 0: plain circle. 1: an English 9. 2: an English 2, sometimes with a loop at the lower left. 7: an English 6
  (or a U with a loop at the lower right). These agree with the text.
- 3: an English 3 whose bottom sweeps left and then out to the right as a wide tail or flat loop. Wider at the
  bottom than the text suggests.
- 4: text says "figure eight". Photos: the LOWER loop is closed but the top is OPEN, two arms spreading up-left and
  up-right (an X or gamma on top of a loop); 2 of 5 have no loop at all (a gamma shape).
- 5: text says "y with a hook". Photos: an open cup (U) at the top, a small loop at the lower left and a long tail
  running out to the lower right. Looks like an English 4 standing on a base stroke.
- 6: an epsilon with 2-3 bumps opening right and a tail at the lower right (sometimes a small loop).
- 8: flat top bar, then a curve down the left and out to the right at the bottom (Z-like or C-like). Two of five
  have the bar only on the right half, which makes them a "C with a lid".
- 9: text says the loop is at the bottom left. Photos: the closed loop is at the TOP, and the stroke then sweeps
  down to the bottom (an S with a closed top).

## What I found in the network
- conv2 channels are oriented stroke detectors (probes in `an2.py`): ch14, ch19, ch5, ch2 horizontal; ch0, ch11,
  ch25 vertical; ch1, ch16, ch20, ch23, ch24 the "/" diagonal; ch31, ch18, ch7 the "\" diagonal.
- 32 of 128 fc1 units are dead on MNIST and on the examples.
- English head on the Devanagari examples (`an1.py`): 0 -> E0, 1 -> E9, 2 -> E2, 7 -> E6 on all five; 4 -> E8
  (the gamma one -> E7); 3 -> E2 with some E3/E5; 5 -> E2/E4; 6 -> E5/E2/E6; 8 -> scattered, but E4 strongly
  negative (-9 to -15); 9 -> E5/E3/E8. So the network already separates {0}, {1}, {7} and partly {4}; the hard
  group is {2, 3, 5, 8} (all "2-like") and {6, 8, 9}.
- Useful fc1 units (`an3.py`; ranges are activations over the five examples):
  - closed round top / lid: u24, u27 (0 and 8 only), u20 (0 and 7), u77, u57, u36.
  - English-9 units: u0, u58, u85, u94, u67, u48 (fire only on Devanagari 1).
  - English-2 units: u9, u19, u63, u2, u96 (2 strongest, 3 weaker).
  - 3-specific: u105, u65, u79, u81, u16 (on for 3, low for 2).
  - lower-loop / crossing: u14, u35, u102 (4 strongest; silent on 2 and 3).
  - 5: u83, u21, u28, u29. 6: u60, u126 (off for 8), u36, u22, u86 (off for 2).
  - English-6 units: u73, u121, u22, u46, u101 (7).
  - 8: u80, u47, u110, u109, u5 on top of the lid units. 9: u88, u116, u95, u59.

## How each class was built
Three parts, all in `edit.py`: (1) a few rows of the English head, scaled; (2) +1 for units that fire on all five
examples of the digit and are low on its look-alikes, -1 for units silent on the digit but active on look-alikes;
(3) one new unit.
- 0 = 0.5 x English-0 + lid/round units - units of open or tailed shapes.
- 1 = 0.5 x English-9 + English-9 units - body units of 2/3/5.
- 2 = 1.0 x English-2 + English-2 units - 3-specific units - lid units - lower-loop units - 2 x cup.
- 3 = small English 2/3/5 mix + 3-specific units - lid and lower-loop units.
- 4 = 0.4 x English-8 + lower-loop/crossing units - English-2/3/9 units.
- 5 = 0.5 x English-4 + u83, u21, u28, u29 + 2.5 x cup - units that are on for 2, 3, 4, 9.
- 6 = small English 5/6 + (round-left units AND u60/u126/u28) - English-2 units - lid units.
- 7 = 0.5 x English-6 + English-6 units - lid units - units for tailed digits.
- 8 = -0.2 x English-4 + lid units + u80, u47, u110, u109, u5, u78, u96 - 2 x u60 - units on for 6 and 0.
- 9 = small English 3/8/5 + u88, u116, u95, u59, u87, u112 - lid, English-9-tail and lower-loop units.

## New unit
- **cup** (fc1 unit 128): template on pool2. +0.5 on vertical channels (ch0, ch11) in the top two rows, +0.5 on
  horizontal channels (ch14, ch19) in row 2, columns 0-3 (the cup floor), -1.0 on horizontal channels in the top
  two rows, bias -3. It fires 5-11 on all five 5s and 0 on every 2, 3, 6, 8 and 0. Needed because the network read
  5 as English 2 and nothing existing separated the open cup from a closed top arc. Head weights: 5: +2.5,
  2: -2, 3: -1, 8: -1.
- Tried and dropped: a "top bar" unit (horizontal channels, row 1) for 8 and a "base stroke" unit. Both worked on
  the upright examples but collapsed under 12 degrees of rotation, so they are not in the final weights.

## What I could not do
- 8 versus 6. The C-shaped 8s and the epsilon 6 differ only by the small middle cusp, which I could not isolate on
  the 5x5 pool2 grid. About a third of jittered 8s are read as 6.
- 4 has two different shapes (loop and gamma); the gamma form rests on few units.
- The +1/-1 unit lists were adjusted over about seven rounds while watching the 50 examples and their jittered
  copies. No optimizer, regression or mean-activation step was used, but this is hand tuning on the same 50
  images, so the example and jitter scores are optimistic.
- Class scores are not calibrated against each other (each class sums a different set of units); class 6 tends
  to absorb uncertain inputs and class 7 scores highest.

## Scripts (all in this folder)
- `edit.py`: the deliverable; `python edit.py` also writes `edited_weights.npz`. Loads no images.
- `check.py`: English accuracy before/after, head shape, accuracy on the 50 examples.
- `an1.py` English logits on the examples; `an2.py` conv filter / stroke-probe dissection; `an3.py` per-unit
  response table; `an4.py` enlarged class strips into `view/`; `an5.py` pool2 stroke maps per example;
  `an6.py` candidate geometric units; `an7.py` which units drive a given confusion.
- `aug.py` jittered copies of the examples (evaluation only); `ev.py` margins, jitter accuracy, confusion matrix.
