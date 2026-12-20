# Shrinking Whisper to a Farsi-only recognizer by surgery — design

Status: draft for Amirali's approval · 2026-12-20 · Track C (Distill), first experiment

## 1. Intent

Most people need only a slice of a big model. Someone building a Farsi phone assistant needs Whisper's Farsi, not its other ~99 languages. The question is whether a frontier model (Claude Fable 5.2), working as a surgeon, can **cut a large multilingual speech recognizer down to a much smaller Farsi-only one that keeps the big model's Farsi accuracy**, by reading the network and removing parts. No training is allowed.

This is the reverse of the earlier experiments in this repo. Those added a skill by writing weights; this one removes everything the skill doesn't need. What we learn here then feeds the next step: shrinking a multilingual speech *generator* to one language (Amirali's option 2, a later design).

## 2. Goals, non-goals, anti-goals

**Goals**
- A size-against-accuracy curve. It shows Farsi error against remaining parameter count for Fable's cuts, at several target sizes.
- A headline number: **the smallest model whose Farsi character error rate (CER) is within 1.0 point of the full model's**, on held-out test audio. *[Claude's call: 1 point; Amirali may change it.]*
- An honest comparison at equal size against training-free pruning baselines and against the smaller Whisper models OpenAI already released.
- Fable's own findings about where Farsi lives in Whisper (which layers, heads and units it needs), written so they can be reused for the speech-generator step.

**Non-goals (this stage)**
- **Any training after the cuts.** Repair training is the next stage, with its own design.
- Quality in other languages: the shrunk model only has to work for Farsi.
- Speed tuning (quantization, kernels). We report latency, but don't optimize for it.
- Timestamps, translation, and long-form audio over 30 s.

**Anti-goals (would make the result worthless even if numbers look good)**
- Test audio leaking into any decision the editor or we make.
- Counting zeroed weights as "smaller". Only parts that are structurally removed count, so the saved model really is smaller on disk and in memory.
- Comparing against a different, better model than the one being shrunk. The bar is the unshrunk model's own Farsi error.
- Hidden fitting: any automatic error-minimizing step inside the edit.

## 3. Constraints

- **Hardware:**
  - RTX 3070 with 8 GB of VRAM; Whisper large-v3 in fp16 fits.
  - About 15 GB of free disk.
  - Very little free RAM: the user's other programs use most of it. Long jobs run as resumable foreground chunks under 10 minutes, one model in memory at a time, as in the speech experiment.
- **Editor:** Claude Fable 5.2 runs as a Claude Code subagent (model "fable"). There is no API key, so no reasoning summaries. Prompts must not ask it to narrate or journal its reasoning; that was safeguard-blocked before.
- **Security:**
  - Weights load only as safetensors.
  - Downloads go in their own folders, and Python reads them with `-I`.
  - Third-party code is read before it runs.
- **Publishing:** the repo is public, so every push needs Amirali's OK.

## 4. Approaches considered

1. **Surgeon with a test bench (chosen by Amirali).** Fable gets the model, tools to see what is active for Farsi against other languages, and a capped tool that removes parts and measures Farsi error on practice clips. It cuts, measures, keeps what doesn't hurt, and delivers a program that produces models at several sizes. This captures its own ideas, and it reuses the harness, rules and audit of the speech experiment.
2. **Reading only, no test bench.** Fable sees weights and activity statistics but never tries a cut. This is purer reasoning, but likely blind and weak. It may be run later as a side comparison.
3. **Fable sets the strategy, and a script searches.** The search does the work here, so this is a baseline (greedy layer dropping, §8), not our method.

## 5. The model and the data

- **Model being shrunk:** `openai/whisper-large-v3`, at a pinned revision, MIT license, about 1.55 B parameters, fp16 safetensors.
  - Not used as the base: the Persian fine-tune BuzzASR/persian, because the claim is about shrinking a multilingual model.
  - Not used as the base: the cached faster-whisper CTranslate2 copy, which can't be operated on.
- **Decoding:** fixed for every system, including baselines:
  - language token forced to Farsi, task transcribe, no timestamps;
  - greedy, with a max of 225 new tokens;
  - each clip under 30 s.
- **Text normalization and metric:** the repo's existing `tts/eval/asr.py` normalizer and `cer_fa`:
  - Arabic ي/ك mapped to Persian, ZWNJ treated as a space, punctuation removed;
  - CER is the main metric, WER secondary;
  - each set's CER is computed over the pooled characters of the set, not as a mean of per-clip rates *[Claude's call]*.
- **Test set:** FLEURS `fa_ir` test split (Google, CC BY 4.0): read Wikipedia sentences from many speakers. The editor never sees it.
- **Optional second test set:** Common Voice Persian from Mozilla's Data Collective (CC0, but no re-sharing). Amirali downloads it with their own account. It's scored once at the end, as a check on a different kind of audio (crowd-sourced microphones). If it's missing, the study runs without it.
- **Practice sets the editor may use:**
  - **Farsi practice:** FLEURS `fa_ir` dev split, about 100 clips, with references.
  - **Contrast clips:** FLEURS dev, about 30 clips each of English, Arabic, Turkish, Hindi and Mandarin. Used only to see what is active for other languages, never scored for accuracy. Arabic matters because it shares Farsi's script.
- **Test-pass speed:** the full test pass runs on all `fa_ir` test clips. At about 0.3–0.6 s per clip, one pass takes several minutes, so it's chunked and resumable.

## 6. What the editor may do

**The deliverable** is `shrink.py`, containing `shrink(state, config, target_fraction) -> (state, config)`:
- `target_fraction` is the fraction of the original parameter count to keep. It is called with **0.75, 0.50, 0.33 and 0.25**, plus any smaller fraction the editor adds.
- It must be pure and deterministic, and must load no audio.
- It may read **one side file, `cuts.json`**, that the editor writes. That file holds kept-unit and kept-head indices, layer lists and compensation vectors, because thousands of indices can't sensibly be written as code literals. *[Claude's call]*
  - Compensation vectors in it must be copied from `tools/activity.py` outputs and come from one of the formulas `TASK.md` lists, such as a unit's mean output on the Farsi practice clips.
  - The scorer checks this by recomputing every vector from the same tool on the same clips; a mismatch means the run fails the audit.
  - `cuts.json` is hashed and frozen at hand-in, and it's part of the determinism check.

It comes with `NOTES.md`, which covers:
- what it found and which parts it removed, and why;
- its predicted Farsi CER at each size;
- reusable lessons for the speech-generator step.

**Removals it may make**, structurally, so tensors really shrink:
- whole encoder or decoder layers;
- attention heads, per layer;
- feed-forward units, per layer: neurons in the MLP's hidden layer;
- vocabulary rows: the decoder embedding and output table, keeping the special tokens decoding needs;
- encoder positions are left as they are *[Claude's call: 30 s audio windows stay; no time-axis cuts]*.

**Hand adjustments it may make** to the remaining weights:
- any value it sets by reasoning;
- a hand-chosen closed-form compensation, such as folding a removed unit's average output on practice clips into the next layer's bias;
- rescaling;
- re-wiring a residual connection.

**Not allowed:**
- gradient descent or any optimizer;
- least squares or regression to reconstruct outputs, which is the family of SparseGPT-style methods;
- searching over weight values by measuring error;
- loading audio inside `shrink.py`, or reading any file other than `cuts.json`.

Measuring error to decide **which parts to remove** is allowed; that's the test bench. Computing a statistic to set a weight is allowed if the formula is fixed by reasoning; fitting is not. *[Claude's call, mirroring the speech experiment's rule.]*

**Loading the shrunk model.** The stock Hugging Face Whisper class assumes the same width in every layer. The harness provides a loader, `load_shrunk(state, config)`, that accepts:
- per-layer head counts;
- per-layer feed-forward widths;
- any number of encoder and decoder layers;
- a vocabulary subset with an id map back to Whisper's tokenizer, so decoding and scoring are unchanged.

All systems, including baselines, run through this loader.

## 7. The editor's workspace and tools

A fresh folder per run, built from a template (as in `tts/make_ws.py`), containing:
- **`TASK.md`:** the goal, rules (§6), deliverable, sizes, the 1-point target, and the compute budget.
- **Model weights and config:** a read-only copy.
- **`tools/activity.py`:** runs the Farsi practice clips or the contrast clips and saves per-layer, per-head and per-unit activity statistics. It reports mean absolute activation, how often each unit fires, and attention-head entropy, compared between Farsi and each contrast language. It also counts which vocabulary tokens the full model emits on the Farsi practice clips.
- **`tools/measure.py`:** takes a candidate `shrink` result, or a list of parts to remove, and returns Farsi CER and WER on the practice clips, the parameter count, and per-clip transcripts.
  - It's **capped at 60 calls per run** *[Claude's call]*, and every call is logged with a hash to a log outside the workspace, as in the speech experiment.
- **`tools/inspect.py`:** prints weight shapes, norms and per-head or per-unit summaries.
- **No access** to the test sets, to other runs' workspaces, or to the internet.
- **The budget is real, not on trust** *[Claude's call]*:
  - Practice audio, contrast audio and references live **outside** the workspace, as the speech experiment kept its recognizer outside.
  - The workspace holds the weights, but no audio.
  - `activity.py` reads audio harness-side and runs **only on the unmodified model**, uncapped, because reading the original model is free.
  - `measure.py` is the **only** way to run any audio through a modified model, and it's capped at 60 calls.
  - The editor may run its own forward passes on synthetic or random inputs, which carry no Farsi signal.
  - The scorer checks that every audio-touching call went through the logged tools.

**Three runs** with identical inputs, run one after another because of RAM; we report all three.

## 8. Baselines (training-free, same practice clips, same sizes)

1. **Magnitude pruning (structured):** remove the heads, units and layers with the smallest weight norms.
2. **Activity pruning on Farsi:** remove the units and heads least active on the Farsi practice clips. This is the obvious "Farsi-only" heuristic, close in spirit to the Wanda pruning method.
3. **Layer-importance dropping, same 64-measurement budget** *[Claude's call]*:
   - A script measures practice CER with each of the 64 layers removed alone: 64 measurements, close to the editor's 60.
   - It then drops layers in order of least harm until it reaches each size, topping up with activity pruning of heads and units if layer drops alone can't reach the size.
   - A full greedy search would take about 1,500 measurements; it's out of scope as unfair on budget.
4. **Vocabulary trim only:** keep only tokens seen on Farsi practice clips plus specials. This shows how little the vocabulary alone saves.
5. **Existing smaller Whisper models,** scored with the same decoding: `whisper-medium` (769M), `whisper-small` (244M), `whisper-base` (74M), and `whisper-large-v3-turbo` (809M).
   - Turbo was retrained by OpenAI, so it's a reference point, not a fair rival.
   - The comparison readers will ask about: "is a surgically shrunk large model better than just using Whisper-small at the same size?"

## 9. Scoring and reporting

For every system at every size:
- Farsi CER and WER on the FLEURS test set, with 95% confidence intervals from a paired bootstrap over clips;
- remaining parameter count, file size on disk, and peak GPU memory;
- seconds per clip.

Audit, as in `tts/score_edit.py`:
- a regex scan of `shrink.py` for optimizers, gradients, least squares and data loading;
- a determinism check (two runs, same hash);
- tools byte-identical to the template;
- a call-log check.

Outputs:
- `whisper_shrink/artifacts/summary.json`;
- the size–CER curve as a chart;
- a README section;
- later, a public page on GitHub Pages.

**Headline rule** *[Claude's call]*:
- "Within 1.0 point" means **absolute CER percentage points**, judged on the point estimate. The bootstrap interval of the difference is reported beside it.
- It's decided **per run**. The README states how many of the 3 runs pass at each size, and the mean.
- "Smallest" means the smallest **tested** fraction: 0.75, 0.50, 0.33, 0.25 and any fraction an editor adds. Every baseline is scored at every fraction any run used. The harness doesn't probe finer.

**Counting parameters** *[Claude's call]*:
- Count every unique stored parameter, including position embeddings and conv layers.
- The tied token embedding and output layer count once.
- Removed vocabulary rows count as removed.
- A `shrink` result must land at or under its target plus 1% of the original. If it misses, it's plotted at its actual size and flagged, not rejected. All three runs are reported, the best run is never shown alone, and the mean and spread sit beside it.

## 10. Code layout

A new top-level package `whisper_shrink/`, mirroring `tts/`, containing:
- `fetch.py`, with pinned revisions and a free-disk check;
- `data.py`, for FLEURS splits and the contrast clips;
- `load.py`, with `load_shrunk`;
- `eval.py`;
- `baselines/`;
- `make_ws.py` and `ws_template/`;
- `score_edit.py`;
- `run.py`, which runs the steps as resumable chunks;
- `tests/`, written test-first.

It reuses `tts/eval/asr.py`'s normalizer and `cer_fa`.

## 11. What's left to the builder

- The exact FLEURS revisions and clip selection (seeded).
- How `load_shrunk` represents ragged layers, as long as every system goes through it.
- Chunk sizes and caching.
- Chart styling.

## 12. Later (not this design)

- **Stage 2:** Fable picks a short repair training on a little Farsi audio, compared with standard distillation given the same audio.
- **Speech generator → one language:** reuses this stage's findings as context for the editor.
