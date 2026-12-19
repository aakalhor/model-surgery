# Task: give an English-digit network a Devanagari-digit head, from a description and 5 example photos per digit

You are editing a small trained CNN by writing its weights directly. It was trained only on
English handwritten digits (MNIST) and reaches ~98.8% on them.

**Goal:** add a new 10-way output head, `new.W` (shape 10 x F) and `new.b` (10,), that
reads the network's fc1 features and classifies handwritten Devanagari (Hindi/Nepali/Marathi) digits ०–९
(class i = the digit with value i). It will be scored on thousands of real handwritten Devanagari digits by writers you have not seen.

What you know about Devanagari digits:
- `devanagari_digits.md`: text descriptions of their strokes (a draft; real handwriting may differ —
  trust the photos where they disagree).
- **5 real handwritten examples of each digit**, already preprocessed exactly like the network's
  inputs: `examples.npz` (`x`: 50 uint8 28x28 images, `y`: labels 0–9, five of each), and as
  viewable PNGs in `examples/` (`contact_sheet_rows_are_digits_0_to_9.png` shows all 50: row i =
  digit i; also one PNG per example, upscaled 4x). **Look at them** with your image viewer.

## What is in this folder
- `base_weights.npz`: the trained weights (conv1 16x1x3x3, conv2 32x16x3x3, fc1 128x800, fc2 10x128, plus biases).
- `numpy_forward.py`: the exact forward pass in numpy, including the input preprocessing contract. Read its docstring.
- `mnist_sample.npz`: 2000 English MNIST test images (`x`, uint8 28x28) and labels (`y`).
- `devanagari_digits.md`, `examples.npz`, `examples/`: as above.

## What you may do
- Read and analyze the weights any way you like (statistics, unit-by-unit inspection, your own
  interpretability analyses: dissection with stroke probes, feature visualization, attribution).
- Run forward passes (numpy) on MNIST images, on the 50 Devanagari examples, and on synthetic images
  you draw yourself (numpy / PIL primitives). Look at how existing units respond to each Devanagari digit.
- Decide which existing features already distinguish the Devanagari digits, and which are missing.
- Add new units if you need a feature the network lacks: e.g. add rows to fc1 (new fc1 units), or new
  conv2 channels. If you add units, the English head `fc2.weight` must get zero weights for them (pad
  its columns), so English behaviour is unchanged. `new.W` must then match the new fc1 width.
- Change existing weights only if English accuracy on `mnist_sample` stays within 0.5 points of the original.

## What you may NOT do (this is the scientific constraint; please respect it strictly)
1. **No fitting weights to data.** Do not set weights by least squares, regression, perceptron
   updates, gradient descent, any optimizer, or any automatic procedure that adjusts weights to
   minimize error on images (the 50 examples, MNIST, or drawn). Set weights by reasoning: choosing
   which features map to which digit and how strongly, from your analysis. Computing statistics to
   *inform* a hand-written rule is fine (e.g. "unit 37 fires strongly on all five class-7 examples and
   never on class 8, so give it +3 for 7 and -2 for 8"). It is the automatic step that is forbidden.
   **In particular, do not use the examples' (or any images') mean activations as weights** — that is
   prototype imprinting, which is the baseline you are being compared against. Your weights must be
   your own decisions, written into the code with reasons.
2. No torch, no other ML libraries for training. numpy and PIL (for drawing/analysis only) are fine.
3. **Do not read, list, or open any file outside this folder** (`spike/editor_ws_devanagari`). Other folders
   hold the held-out test data; looking at them would invalidate the experiment. No downloads, no fonts.
4. Do not "memorize" the 50 examples (e.g. a unit per example). The head must generalize to new writers.

## What to deliver (in this folder)
- `edit.py` with a function `edit(weights: dict) -> dict` that takes the base weights dict (numpy
  arrays) and returns the full new weights dict including `new.W` and `new.b` (and any
  enlarged layers). Deterministic, pure numpy, runnable on its own, and it must NOT load
  `examples.npz` or any image: all numbers it uses are written in the code.
- `NOTES.md`: what you saw in the photos (including where they differ from the text), what you found
  in the network (which units do what), how you designed each Devanagari class's weights, what new units
  you built and why, what you could not do, and your expected accuracy on unseen Devanagari handwriting.
  List your analysis scripts (keep them in this folder).
- Run `edit.py` yourself and confirm English accuracy on `mnist_sample` is still within 0.5 points of
  the base, and that `numpy_forward.forward(..., return_all=True)["new_logits"]` has shape (N, 10).
  Report accuracy on the 50 examples too, but remember they are what you designed from, so it is not
  a fair estimate.
