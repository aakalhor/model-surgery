# Task: cut VoXtream3 down to a pure Farsi speech generator

You are working on a research study. `model/` holds VoXtream3, an open text-to-speech model that speaks
80 languages, already reduced to one fixed voice: the parts that listen to a new voice sample were
removed, and the female voice it speaks in is stored as a fixed table. That fixed-voice model has
**500,036,130 parameters**. Every size below is a fraction of that number.

The small model must speak **pure Farsi** in one fixed female voice. It may lose every other language, English included (English words would just be read with Farsi sounds).

**Goal:** remove as much of the model as you can while it still speaks as well as before. You do this as a
surgeon: by reading the network and removing parts. **No training of any kind.**

## What the model is made of

| Part | What it does | Layers | Parameters |
|---|---|---|---|
| `phone_former` | reads the phonemes of the text | 6, width 1024, 8 query heads of size 128 sharing 2 key/value groups, MLP 4096 | 91M |
| `temp_former` | the main model, one step per 80 ms audio frame | 12, width 1024, 16 query heads of size 64 sharing 4 key/value groups, MLP 4096 | 182M |
| `dep_former` | fills in the detail codes of each frame | 2, width 1024, 8 query heads of size 128 sharing 2 groups, MLP 4096 | 30M |
| `mog_head` ("palette") | turns the main model's output into the frame's first sound code: a trunk of 3 MLP layers (1024→4096→1024), then 1024 mixture components, each with a 256-number mean and a rank-64 spread (`mog_rank` lists those 64 dimensions) | 3 trunk layers + components | 123M |
| Mimi decoder transformer (`mimi_tr`) | first stage of turning sound codes into audio | 8, width 512, 8 heads of size 64, MLP 2048 | 25M |
| Mimi convolutional decoder (16M), detail-code head `sem_head` (13M), audio code embeddings (8M), other small tables | the rest | not removable | 48M |

Names are as in `python tools/weights.py list`. The layout of what is kept is in `model/layout.json`.

## How we judge it

The full model's numbers on the 40 Farsi practice sentences:

- Farsi CER (character error rate of a strong Persian recognizer listening to the audio): **1.7%**
- Speaker similarity to the voice prompt (cosine of a speaker-recognition model, 1.0 is identical): **0.910**

A cut model is "as good as the full model" on unseen test sentences (which you never see) if:
- its Farsi CER is at most **1.0 point** above the full model's own;
- its speaker similarity is at most **0.05** below the full model's own;
- (Target 1) it keeps the English words as described above.

The model samples randomly, so the same model gives slightly different numbers each time; the study's
seeds are fixed, so `measure.py` gives the same numbers for the same model.

## What you deliver (in this folder)

1. **`shrink.py`** with a function `shrink(state, config, target_fraction) -> (state, config)`.
   - `state, config` are exactly what `tools/cutlib.load_full()` returns (a dict of tensors and the
     layout). Return a new pair; do structural removal with `cutlib.apply_cuts` so the harness can load
     the result.
   - `target_fraction` is the fraction of the 500,036,130 parameters to KEEP. We call it with **0.75, 0.50,
     0.33 and 0.25**. If you think a smaller size works, add it to `EXTRA_FRACTIONS = [...]` at the top of
     `shrink.py`; every baseline is then scored there too.
   - A result counts at a fraction only if its parameter count is at most (fraction + 0.01) x 500,036,130.
     Parameters are every stored tensor the model reads, counted once, added bias vectors included.
   - It must be deterministic, load no audio, and read no file except **`cuts.json`** (next to it).
2. **`cuts.json`**: the data `shrink.py` needs (kept head and unit indices, layer lists, component lists,
   compensation vectors). It is hashed and frozen when you finish.
3. **`NOTES.md`**:
   - what you found about which parts of the network matter for this voice and language, which parts you
     removed, and why;
   - your predicted Farsi CER, speaker similarity (and, Target 1, English words kept) on the practice
     sentences AND on the unseen test sentences, for every fraction;
   - lessons for a later stage that may repair a cut model with a little training: which parts it should
     repair first and why.

## Removals you may make (structural: tensors really shrink)

- whole layers of `phone_former`, `temp_former`, `dep_former`, `mimi_tr`, or the palette trunk (`mog.trunk`),
  always keeping at least one layer of each;
- query heads, or whole key/value groups (a group goes with all its query heads), in `phone_former`,
  `temp_former`, `dep_former`; heads in `mimi_tr`;
- MLP units (hidden neurons) of any of those layers and of the palette trunk;
- palette components, and dimensions of the palette's low-rank shapes (`mog_rank`);
- rows of the phoneme and language embedding tables (a removed row reads as zeros).

### The `apply_cuts` format (all indices are ORIGINAL ones, as in the unmodified model)

```json
{
  "drop_layers": {"temp_former": [3, 7], "mimi_tr": [5], "mog.trunk": [1]},
  "kv":  {"temp_former.0": [0, 2, 3]},
  "q":   {"temp_former.0": [0, 1, 8, 9, 12]},
  "heads": {"mimi_tr.2": [0, 1, 5]},
  "mlp": {"temp_former.4": [list of KEPT units], "mimi_tr.1": [...], "mog.trunk.0": [...]},
  "mog_components": [list of KEPT components],
  "mog_rank": [list of KEPT rank dimensions],
  "phone_rows": [list of KEPT phoneme rows], "lang_rows": [list of KEPT language rows],
  "bias_add": {"temp_former.4": [1024 numbers]}
}
```

`kv`, `q`, `heads`, `mlp` and the lists list what you KEEP (an empty `mlp` list removes the MLP's units).
`bias_add` adds a bias vector to the output of that layer's MLP. `cutlib.apply_cuts(state, config, cuts)`
returns a new `(state, config)`; you may call it several times, always with original indices.

## Hand adjustments you may make to what remains

- any value you set by your own judgement, written in `shrink.py`; rescaling;
- **one listed compensation formula**, `mlp_mean`: when you remove units `removed` from layer
  `<part>.<i>`, you may add to that layer's MLP output bias
  `W_down[:, removed] @ mean_act[removed]`
  where `mean_act` is `stats/practice_fa.npz["<part>.<i>.mlp.mean_act"]` (the unit's mean input to the down
  projection on the Farsi practice sentences) and `W_down` is the ORIGINAL down-projection weight.
  `cutlib.compensation(state, stats, part, removed)` and `tools/activity.py comp` compute it.
  Our scorer recomputes every `bias_add` this way from its own copy of the statistics; a `bias_add` that
  differs fails the audit. Any other changed tensor is allowed but listed, and `NOTES.md` must explain it.

## Not allowed

- gradient descent, optimizers, `backward`, or any training;
- least squares, regression, pseudo-inverses or any fitting of weights to reproduce outputs;
- searching over weight VALUES by measuring error;
- loading audio anywhere, or reading any file in `shrink.py` other than `cuts.json`;
- looking outside this folder (other folders hold the test sentences and audio; reading them would
  invalidate the study), and using the internet.

Measuring error to decide WHICH parts to remove is allowed: that is what `tools/measure.py` is for.

## Tools (run from this folder)

- `python tools/activity.py ...`: statistics of the UNMODIFIED model in `stats/`: Farsi practice
  (`practice_fa.npz`), 30 sentences each of English, Turkish and Hindi in the same voice
  (`contrast_*.npz`). Per layer: each MLP unit's mean input to the down projection (`mlp.mean_act`),
  mean |value| (`mlp.mean_abs`), spread (`mlp.std`) and firing rate (`mlp.fire_rate`); each head's mean
  output norm and its spread (`head.out_norm`, `head.out_norm_std`); how often each palette component is
  picked (`mog.component.count`); which phoneme and language rows are read (`phone_rows.count`,
  `lang_rows.count`). Frame-level statistics count **speech frames only** (silence is left out); the
  phoneme reader counts every phoneme. Run `python tools/activity.py` for the commands, or load the npz
  files with numpy.
- `python tools/weights.py ...`: shapes, norms and per-head / per-unit summaries of the weights.
- `python tools/measure.py <file.json>` or `python tools/measure.py shrink.py <fraction>`: builds the cut
  model, speaks the practice sentences and prints the numbers above, the parameter count and fraction,
  how many clips ran into the length cap (a broken model can babble without stopping), and 8 sample
  transcripts. **This is the only way to run a modified model, and you have 60 calls in total.** Each
  takes several minutes (give the shell command a 20-minute timeout). Calls are logged outside this folder.
- `tools/cutlib.py`: `load_full()`, `apply_cuts(...)`, `count_params(state)`, `compensation(...)`,
  `load_stats(name)`.

## Lessons from an earlier study

An earlier run of this study shrank the Whisper speech recognizer to Farsi the same way. Its editors left
these lessons:
- mean statistics hide units that are quiet on average but matter at certain moments: look at the spread
  (`std`, `out_norm_std`) and firing rate, not only the mean;
- statistics over silence mislead; here they already count speech frames only;
- measure each part of the network separately before combining cuts: one part's damage hides another's;
- below about half the size, removing parts alone tends to break the model; expect quality to fall off
  quickly there and say in `NOTES.md` where the edge is.

Memory is tight on this machine (8 GB GPU, little free RAM): read single tensors with `tools/weights.py`
or `safetensors.safe_open` rather than holding a second full copy of the model while `measure.py` runs.

Work only inside this folder. Keep any analysis scripts you write here; we read them.
