# Shrinking VoXtream3 to a one-voice Farsi speaker by surgery: design

Status: draft for Amirali's approval · 2026-12-20 · Track C (Distill), option 2

## 1. Intent

The Whisper experiment showed that Fable 5.2, working as a surgeon, can cut a multilingual speech *recognizer* down to Farsi only with no training: 75% of the weights at full accuracy, and 66% in one run. This experiment asks the same question for a speech *generator*. Can Fable cut a multilingual text-to-speech model down to **one fixed voice speaking Farsi**, as small as possible, while it still sounds as good as the full model?

This is the "phone assistant that only speaks Farsi" case. A product needs one voice in one language, not 80 languages and voice cloning.

Amirali's decisions:
- **Base model: VoXtream3, female voice.** Picked by ear in the bake-off; it was also the clearest (3.7% recognizer error, real speech 3.6%) and the smallest.
- **One fixed voice:** the model only ever speaks in the female Persian prompt voice. Voice cloning may go.
- **Two targets, in order:**
  - **Target 1:** Farsi **with English words inside Farsi sentences** ("جلسه درباره‌ی machine learning"), because a real assistant meets them constantly.
  - **Target 2:** pure Farsi.
- **Surgery only:** no training of any kind, the same rule as the Whisper run. Repair training is a later stage with its own design.
- "Shrink the model as much as possible", so the headline is the smallest size that still passes the quality bar.

## 2. Goals, non-goals, anti-goals

**Goals**
- For each target, a size-against-quality curve for Fable's cuts at several sizes.
- A headline per target: **the smallest tested size that passes the quality bar (§9)**.
- The cost of keeping English words: Target 1's smallest passing size against Target 2's.
- An honest comparison at equal size against training-free pruning baselines, and against a small model that already speaks Farsi (our Fable-edited Kokoro-82M).
- Fable's findings about where Farsi, the voice, and English live in a speech generator, written so they carry into the repair-training stage.
- Before/after listening: the capability suite from the tour page, regenerated with the shrunk models, so Amirali can judge by ear.

**Non-goals (this stage)**
- Any training after the cuts.
- Languages other than Farsi (and English words inside Farsi, for Target 1).
- Voices other than the female prompt voice.
- Speed tuning (quantization, the GGUF CPU path). Speed and first-audio delay are reported, not optimized.

**Anti-goals (would make the result worthless even if numbers look good)**
- Test sentences leaking into any decision the editor or we make.
- Counting zeroed weights as "smaller". Only structural removals count; the saved model must really be smaller.
- A shrunk model that stays intelligible but loses the voice or sounds robotic. Intelligibility alone can't pass (§9).
- Hidden fitting: any automatic error-minimizing step inside the edit.
- Presenting the fixed-voice cut (dropping the voice-matching parts) as Fable's achievement. It's reported separately.

## 3. Constraints

- **Hardware:** RTX 3070, 8 GB VRAM, of which about 1.4 GB is used by other apps. About 7 GB of free disk. Very little free RAM. Long jobs run as resumable foreground chunks under 10 minutes, one model in memory at a time, as in the earlier experiments.
- **License:** VoXtream3 weights are CC-BY-NC 4.0. The shrunk models are research results and can't ship in a product. The voice prompt (VoXtream3 prompt set, `fa/female.flac`) is CC BY.
- **Editor:** Claude Fable 5.2 as a Claude Code subagent (model "fable"). No API key, so no reasoning summaries. Prompts must not ask it to narrate or journal its reasoning.
- **Security:** weights load only as safetensors or `weights_only=True`; third-party code is pinned and read before it runs; VoXtream3 runs in its own environment `data/raw/venv_vox`, using the existing `tts_shrink/bakeoff/vox_setup.py`.
- **Publishing:** the repo is public; every push needs Amirali's OK.

## 4. Approaches considered

1. **Surgery only, with a test bench (chosen by Amirali).** Fable studies the model, removes parts, checks cuts on practice sentences with a capped number of tries, and may hand-set a fixed compensation. No training. Cleanest "reasoning alone" claim; directly comparable with the Whisper run. Expected to stop somewhere around 60–75% of the size.
2. **Surgery, then a short repair by the full model as teacher.** Reaches smaller sizes, but mixes training into the result. Left for the next stage.
3. **Teach a small model from scratch (distillation).** The standard method; most GPU time; not our method. A baseline for the repair stage, not this one.

## 5. The model, its parts, and the data

**Model:** `herimor/voxtream3` at rev `85b52c66842b2b6547455be1c258a25d306b09b4`, with the Mimi codec at the pinned revision recorded in `data/raw/voxtream3/MIMI_REVISION`. The three generator transformers are llama-style (torchtune) with grouped attention and gated MLPs, no biases. The Mimi decoder transformer has 8 layers with a plain MLP. The sound palette has a shared 3-layer gated MLP trunk plus per-component tables:

| Part | Shape | Weights |
|---|---|---|
| Phoneme reader `phone_former` | 6 layers, 8 query / 2 key-value heads, MLP 4096 | 91.2M |
| Main time model `temp_former` | 12 layers, 16 / 4 heads, MLP 4096 | 182.5M |
| Detail model `dep_former` | 2 layers, 8 / 2 heads, MLP 4096 | 30.4M |
| Sound "palette" `mog_head` | shared trunk (3 gated-MLP layers, 1024→4096) ~38M; 1,024 mixture components (`proj_mus`, `low_mat` with low rank 64, `proj_logits`) ~84M | 123M |
| Other generator parts | `sem_head`, `audio_embeddings`, `mog_ar_head`, `mog_codebooks`, phoneme and language tables, projections | ~46M |
| Mimi decoder (+ its 8-layer transformer, quantizer) | | 57.3M |
| Mimi encoder (+ its transformer, downsample) | | 38.8M |
| ReDimNet2 voice-matching model | | 4.75M |
| **Total** | | **~574M** |

**The fixed-voice cut (structural, reported separately).** With one voice, the prompt's codes, speaker embedding and prompt-frame embeddings are computed once and saved as `voice.pt`. Everything that then never runs is removed before the study starts:
- the Mimi encoder, its transformer and downsampler (38.8M) and ReDimNet2 (4.75M);
- the 31 `rvq_rest` codebooks (~16.3M): decoding only reads `rvq_first` and `rvq_rest.output_proj`;
- `mog_codebooks` levels 4–31 (~14.7M): with `mog_input_codebooks = 28` they are only read to embed prompt frames, which `voice.pt` now holds.

That takes 574M to **about 500M; `voice.py` computes the exact count**, and the fixed-voice model must produce the same audio as the full model, same seeds (checked by a test). **All size fractions in this study are of this fixed-voice model**, so free cuts don't flatter Fable's numbers. *[Claude's call]* Sizes against 574M are shown beside them.

**Size floor.** Parts no rule lets anyone remove (embeddings, projections, `sem_head`, Mimi's convolutional decoder, and so on) come to roughly 50M, about 10% of the fixed-voice model (`voice.py` reports the exact figure). So 0.25 needs deep cuts everywhere; if a run can't reach a size, that's reported, not hidden.

**Generation settings, fixed for every system:**
- the female prompt via `voice.pt`;
- VoXtream3's default sampling settings, with `torch.manual_seed(1000 + i)` for sentence i, so each sentence gets the same seed in every system *[Claude's call]*;
- default speaking rate, non-streaming text input (streaming is only checked in the capability suite);
- **English words reach the model as a real assistant would send them: raw Farsi text with English words in Latin letters, `language="fa"`, and VoXtream3's own word-level language detector** tagging the English words. *[Claude's call]* The detector isn't pruned, so it tags identically for every system; its tagging is checked once against the hand tags in the sentence file and reported.

**Scoring tools:**
- **Farsi intelligibility:** the strong Persian recognizer `BuzzASR/persian` via `tts/eval/asr.py`, `cer_fa`, pooled characters per set, as in the bake-off.
- **English words (Target 1):** multilingual `whisper-large-v3` (already on disk, `data/whisper_shrink/whisper-large-v3`) with no forced language. For each English word in a sentence, a hit if it appears in the transcript in Latin letters (case- and punctuation-insensitive) **or in one of its Persian spellings listed in the sentence file** (Whisper often writes loanwords in Persian script). *[Claude's call]* A pilot on the full model comes first. If the full model's own hit rate is under 60%, the measure can't tell good from bad: it's still reported, but dropped from the pass rule and flagged.
- **Voice:** speaker similarity = cosine between ReDimNet2 embeddings of the clip and of the prompt. ReDimNet2 is the model's own voice encoder, so the number isn't independent; the listening test backs it up.
- **Naturalness:** Amirali's blind listening at the end. No automatic quality score: UTMOS loads unpinned code via `torch.hub`. *[Claude's call]*

**Sentences:**
- **Farsi test set:** 150 FLEURS `fa_ir` test sentences, seeded sample, 6–25 words. The editor never sees them. *[Claude's call: 150 keeps one test pass near 4–5 minutes per system and size.]*
- **Farsi practice set:** 40 FLEURS `fa_ir` dev sentences, excluding the 20 bake-off sentences and the Whisper practice set.
- **English-in-Farsi sets (Target 1):** 70 natural Farsi sentences with 1–3 English words each (tech, work, everyday names), drafted by Claude and checked by Amirali: **50 test, 20 practice**, split by seed before anyone looks at results.
- **Contrast texts:** FLEURS dev text in English, Turkish and Hindi, 30 sentences each. Used only to see what's active for other languages; never scored. Arabic and Chinese need text tools VoXtream3 doesn't install, so they're left out.

## 6. What the editor may do

**The deliverable** is `shrink.py`, containing `shrink(state, config, target_fraction) -> (state, config)`, the same shape as the Whisper run:
- `target_fraction` is the fraction of the fixed-voice model's parameter count to keep. It's called with **0.75, 0.50, 0.33 and 0.25**, plus any smaller fraction the editor adds.
- It's pure and deterministic, loads no audio, and reads only `cuts.json`, a side file the editor writes for long index lists and compensation vectors. Hashed and frozen at hand-in.
- It comes with `NOTES.md`: what it found, what it removed and why, its predicted results at each size, and lessons for the repair stage.

**Removals it may make**, structurally, so tensors really shrink:
- whole layers of `phone_former` (6), `temp_former` (12), `dep_former` (2), and the Mimi decoder transformer (8);
- attention heads: query heads, or whole key-value groups together with their query heads;
- MLP units in any of those transformers;
- in the sound palette (`mog_head`): mixture components (the remaining components' weights renormalize), units and layers of its shared 3-layer MLP trunk, and dimensions of its low-rank (64) part;
- phoneme-table rows the target never uses (with an id map, as Whisper's vocabulary trim), and language-table rows other than Farsi (and English for Target 1);
- the remaining quantizer pieces (`rvq_first`, `rvq_rest.output_proj`) and the acoustic codebooks the generator reads are left as they are *[Claude's call: they define the audio format the decoder expects]*.

**Hand adjustments it may make:**
- any value it sets by reasoning, rescaling, re-wiring a residual;
- **one fixed compensation:** a removed unit's or head's mean output on Farsi practice frames folded into the next layer. These layers have no biases, so the edit may add a bias vector to the output projection; added biases count toward the size. *[Claude's call]* The scorer recomputes every such vector from the same tool on the same sentences; a mismatch fails the audit.

**Not allowed:** gradients or optimizers; least squares or regression to rebuild outputs; searching over weight values by measuring quality; loading audio inside `shrink.py`; reading any file other than `cuts.json`.

Measuring quality to decide **which parts to remove** is allowed; that's the test bench.

**Loading the shrunk model.** The harness provides `load_shrunk(state, config)` that accepts per-layer head counts, per-layer MLP widths, any number of layers per transformer, a reduced palette, and trimmed tables with id maps. Every system, including baselines and the full model, runs through it, so differences come only from the cuts.

## 7. The editor's workspace and tools

Built from a template as in the Whisper run. The lessons the three Whisper editors left are part of the context: give spread-of-values statistics, not just averages; average over speech frames only; measure each part of the network separately.

- **`TASK.md`:** the goal, the target (1 or 2), rules (§6), the deliverable, sizes, the quality bar, the budget, and the Whisper lessons.
- **Weights:** one shared read-only copy, not one per workspace (disk).
- **`tools/activity.py`:** runs the **unmodified** model on the practice sentences or the contrast texts and saves, per part:
  - per layer, head and MLP unit: mean, spread, and how often active, on speech frames only, Farsi against each contrast language (and English-word frames against Farsi frames, for Target 1);
  - how often each palette component is chosen;
  - which phoneme and language rows are used.
  Uncapped, because reading the original model is free.
- **`tools/measure.py`:** the **only** way to run a modified model. Takes a `shrink` result or a list of removals, generates the practice sentences, and returns Farsi CER, speaker similarity, (Target 1) English-word hit rate, parameter count, and per-sentence transcripts. **Capped at 60 calls per run**, every call logged with a hash outside the workspace. One call costs about a minute (40 sentences).
- **`tools/inspect.py`:** weight shapes, norms, per-head and per-unit summaries.
- **No audio, recognizers or test sentences in the workspace**, no access to other runs, no internet. The editor may run its own forward passes on synthetic inputs.

**Runs:** three per target, one after another. Target 2's runs also get Target 1's three `NOTES.md` files, since Amirali asked to do them in order and build on what's learned. *[Claude's call]*

## 8. Baselines (training-free, same practice sentences, same sizes)

1. **Magnitude pruning (structured):** remove the heads, units, layers and palette components with the smallest weight norms.
2. **Activity pruning on Farsi:** remove what's least active on the Farsi practice sentences, using `activity.py`'s numbers, and the palette components chosen least often.
3. **Layer dropping, same budget:** measure practice quality with each of the 28 transformer layers (6 + 12 + 2 + 8 in the Mimi decoder) removed alone, drop in order of least harm, top up with activity pruning to reach each size. Its measurement count is matched to the editor's 60.
4. **Palette trim only:** remove only never-chosen palette components and unused table rows. Shows how much comes "for free".
5. **Reference points, not rivals:**
   - the full fixed-voice model (the bar);
   - our Fable-edited Kokoro-82M Persian model (run b), on the same test sentences: what an existing small model gets.

## 9. Scoring and reporting

For every system, at every size, on the test sentences:
- Farsi CER, with a 95% paired-bootstrap interval of the difference from the full model;
- speaker similarity to the prompt;
- (Target 1) English-word hit rate;
- parameter count, file size, peak GPU memory, speed (real-time factor) and first-audio delay.

**The quality bar** *[Claude's call; Amirali may change it]*. A shrunk model passes when, against the full fixed-voice model on the same test sentences:
- Farsi CER is **within 1.0 point** (absolute), as in the Whisper run;
- mean speaker similarity is **at most 0.05 lower**;
- Target 1 only: English-word hit rate is **at most 10 points lower**.

**Noise floor first.** Sampling is on, and once anything is cut the same seed no longer gives a comparable draw. Before any editing, the full model is scored against itself with three different seed sets. If the largest gap between seed sets exceeds half of any bar, the test uses **2 draws per sentence** and the pass rule uses the mean over draws. *[Claude's call]* The noise floor is reported beside every result.

Decided per run; the README says how many of the 3 runs pass at each size, with the mean. Smallest means the smallest tested fraction. A result more than 1% of the fixed-voice model over its target size is plotted at its real size and flagged.

**Audit**, as in the Whisper run: regex scan of `shrink.py`; determinism (two calls, same hash); tools byte-identical to the template; call-log check; recomputation of every compensation vector.

**Listening (Amirali).** For each target's smallest passing model from each run, plus the 50% models, the in-scope part of the capability suite is regenerated (same sentences, same seeds): Farsi, speaking rates, the rate ramp, English words inside Farsi (Target 1), the long story, word-by-word streaming. A blind page puts them beside the full model. A separate "what was given up" section plays the full model's clips of the abilities removed by design: other languages and other voices. *[Claude's call]* Amirali's ratings are reported next to the numbers.

**Outputs:** `tts_shrink/artifacts/summary.json`; size–quality charts; a README section; later, a public listening page on GitHub Pages.

## 10. Code layout

The package `tts_shrink/` (the bake-off already lives in `tts_shrink/bakeoff/`), mirroring `whisper_shrink/`:
- `voice.py`: builds `voice.pt` from the female prompt;
- `sentences.py`: test, practice and contrast sets, and the English-in-Farsi file;
- `load.py`: `load_shrunk`;
- `eval.py`: generation plus all scores, chunked and resumable;
- `baselines/`, `make_ws.py`, `ws_template/`, `score_edit.py`, `run.py`;
- `tests/`, written test-first.

Generation runs in `venv_vox`; scoring with the Persian recognizer and Whisper runs in the main environment, on saved audio files. Saved clips are deleted once scored, except for the listening set, because of disk space. *[Claude's call]*

## 11. What's left to the builder

- Exact sentence selection (seeded), within §5's rules.
- How `load_shrunk` represents ragged layers and the trimmed palette, as long as every system goes through it.
- Chunk sizes, caching, and when audio is deleted.
- Chart styling.

## 12. Later (not this design)

- **Repair stage:** Fable picks a short repair training with the full model as teacher (no recorded data), compared with plain distillation at the same size.
- **Shrinking a video generator to one style** (2D cartoons), once there's hardware for it.
