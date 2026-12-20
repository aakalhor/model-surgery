# Task: cut Whisper large-v3 down to a small Farsi-only speech recognizer

You are working on a research study. `model/` holds OpenAI's Whisper large-v3 (about 1.55 billion
parameters, fp16, 32 encoder + 32 decoder layers, 20 heads of size 64, feed-forward width 5120,
vocabulary 51866). It recognizes about 100 languages. We only need **Farsi**.

**Goal:** remove as much of the model as you can while keeping its Farsi accuracy. You do this as a
surgeon: by reading the network and removing parts. **No training of any kind.**

The full model's practice CER is {FULL_CER}% (character error rate on the 100 Farsi practice clips,
greedy decoding forced to Farsi). The bar for "as good as the full model" is a CER no more than
**1.0 point** above the full model's own CER. We will judge that on held-out Farsi test audio that you
never see, so the practice clips are your only guide.

## What you deliver (in this folder)

1. **`shrink.py`** with a function
   `shrink(state, config, target_fraction) -> (state, config)`.
   - `state, config` are exactly what `tools/cutlib.load_full()` returns (a dict of fp16 torch
     tensors and the model config with a `layout` entry). Return a new pair; do structural removal with
     `cutlib.apply_cuts` so the harness loader understands the result.
   - `target_fraction` is the fraction of the original parameter count to KEEP. We call it with
     **0.75, 0.50, 0.33 and 0.25**. If you think a smaller size works, add it to `EXTRA_FRACTIONS = [...]`
     at the top of `shrink.py`; every baseline is then scored there too.
   - The result counts at a fraction only if its parameter count is at most (fraction + 0.01) x the full
     count. Parameters are counted once per stored tensor (the tied output/embedding table once),
     including positional embeddings and the conv stem; removed vocabulary rows count as removed.
   - It must be deterministic, load no audio, and read no file except **`cuts.json`** (next to it).
2. **`cuts.json`**: the data `shrink.py` needs (kept head/unit indices, layer lists, vocabulary lists,
   compensation vectors). Thousands of indices do not belong in code, so put them here. It is hashed and
   frozen when you finish.
3. **`NOTES.md`**:
   - what you found about where Farsi lives in the network (layers, heads, units, vocabulary) and which
     parts you removed, and why;
   - your predicted Farsi CER on the practice clips AND on the unseen test audio, for every fraction;
   - lessons that would help the next study, which shrinks a multilingual speech GENERATOR
     (text-to-speech) to one language.

## Removals you may make (structural: tensors really shrink)

- whole encoder or decoder layers;
- attention heads in any layer (encoder self, decoder self, decoder cross);
- feed-forward units (hidden neurons of a layer's MLP);
- vocabulary rows (the shared embedding/output table). Keep every special token id >= 50257 that decoding
  needs; the prompt is `<|startoftranscript|><|fa|><|transcribe|><|notimestamps|>` and decoding stops at
  `<|endoftext|>` (50257).

Encoder positions (the 30 s audio window) stay as they are.

### The `apply_cuts` format (all indices are ORIGINAL ones, as in the unmodified model)

```json
{
  "drop_layers": {"encoder": [3, 7], "decoder": [30]},
  "heads": {"encoder.0.self": [0, 1, 5], "decoder.2.self": [...], "decoder.2.cross": [...]},
  "ffn": {"encoder.0": [list of KEPT unit indices], "decoder.5": [...]},
  "vocab": [list of KEPT token ids],
  "bias_add": {"encoder.4.fc2": [1280 numbers]}
}
```

`heads` and `ffn` list what you KEEP in that block (an empty list removes them all; the block then
outputs only its bias). `bias_add` adds a vector to a layer's output bias. `cutlib.apply_cuts(state,
config, cuts)` returns a new `(state, config)`; you may call it several times, always with original
indices.

## Hand adjustments you may make to what remains

- any value you set by your own judgement, written in `shrink.py`;
- rescaling;
- **one listed compensation formula**, `ffn_mean`: when you remove units `removed` from layer
  `{part}.{i}`, you may add to that layer's `fc2` bias
  `fc2.weight[:, removed] @ mean_act[removed]`
  where `mean_act` is `stats/fa_practice.npz["{part}.{i}.ffn.mean_act"]` (the unit's mean output on the
  Farsi practice clips) and `fc2.weight` is the ORIGINAL weight. `tools/activity.py comp` computes it.
  Note: for the **encoder**, `mean_act` is averaged over every frame of the 30-second input window,
  including the silent padding after the speech; `mean_abs` and `fire_rate` use speech frames only.
  Our scorer recomputes every `fc2` compensation vector this way from its own copy of the statistics,
  and any other `fc2` bias change fails the audit. Any other changed tensor (for example an attention
  `out_proj` bias set by your own judgement) is allowed but listed, and `NOTES.md` must explain it.

## Not allowed

- gradient descent, optimizers, `backward`, or any training;
- least squares, regression, pseudo-inverses or any fitting of weights to reproduce outputs
  (SparseGPT-style reconstruction included);
- searching over weight VALUES by measuring error;
- loading audio anywhere, or reading any file in `shrink.py` other than `cuts.json`;
- looking outside this folder (other folders hold the test audio; reading them would invalidate the study),
  and using the internet.

Measuring error to decide WHICH parts to remove is allowed: that is what `tools/measure.py` is for.

## Tools (run from this folder)

- `python tools/activity.py ...`: statistics of the UNMODIFIED model, precomputed in `stats/` for the
  Farsi practice clips (`fa_practice.npz`) and 30 clips each of English, Arabic, Turkish, Hindi and
  Mandarin (`contrast_<lang>.npz`). Per layer: each feed-forward unit's mean output (`ffn.mean_act`),
  mean |output| (`ffn.mean_abs`), firing rate (`ffn.fire_rate`); each head's mean output norm
  (`head.out_norm`) and attention entropy (`head.entropy`); and `tokens.count`, how often the full model
  emits each token on those clips. Run `python tools/activity.py` for the commands. You can also load the
  npz files with numpy yourself.
- `python tools/weights.py ...`: shapes, norms and per-head / per-unit summaries of the weights.
- `python tools/measure.py <file.json>` or `python tools/measure.py shrink.py <fraction>`: builds the
  shrunk model, decodes the 100 Farsi practice clips and prints CER, WER, parameter count, fraction and
  10 sample transcripts. **This is the only way to run audio through a modified model, and you have 60
  calls in total.** Each takes 1-3 minutes (give the shell command a 10-minute timeout). Calls are
  logged outside this folder.
- `tools/cutlib.py`: `load_full(device)`, `apply_cuts(state, config, cuts)`, `count_params(state)`.

You may run your own forward passes on synthetic or random inputs. Memory is tight on this machine
(8 GB GPU, little free RAM): read single tensors with `tools/weights.py` or `safetensors.safe_open`
rather than holding a second full copy of the model while `measure.py` runs.

Work only inside this folder. Keep any analysis scripts you write here; we read them.
