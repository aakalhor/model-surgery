# Whisper → Farsi-only by surgery: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Measure how small Claude Fable 5.2 can make Whisper large-v3 for Farsi by structural surgery alone (no training), against training-free pruning baselines and OpenAI's smaller Whisper models.

**Architecture:**
- A new package `whisper_shrink/` mirrors `tts/`.
- Pinned downloads and FLEURS splits feed a single loader, `load_shrunk`. It builds a Whisper model with ragged layers (per-layer heads and feed-forward widths, any layer count, vocabulary subset) from a cut state dict.
- A single greedy decode loop scores every system.
- Fable works in a template workspace. Its tools reach audio only through harness-side calls that are logged and capped.
- `score_edit.py` audits and scores its `shrink.py` + `cuts.json` at each target fraction.

**Tech Stack:** Python 3.10, torch 2.12+cu130, transformers 5.8.1, huggingface_hub 1.14, soundfile, jiwer, numpy, pytest.

**Spec:** `docs/superpowers/specs/2026-12-20-whisper-farsi-shrink-design.md`

## Global Constraints

- Model: `openai/whisper-large-v3`, revision `06f233fe06e710322aca913c1bc4249a0d71fce1`, file `model.safetensors` (fp16) + configs/tokenizer only; load safetensors only.
- Data: `google/fleurs`, revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd`, `data/<lang>/<split>.tsv` + `data/<lang>/audio/<split>.tar.gz`. Test = all `fa_ir` test clips; practice = 100 `fa_ir` dev clips; contrast = 30 dev clips each of `en_us`, `ar_eg`, `tr_tr`, `hi_in`, `cmn_hans_cn`. Selection seed 20261220.
- Decoding for every system: prompt `<|startoftranscript|><|fa|><|transcribe|><|notimestamps|>`, greedy argmax over the system's kept vocabulary, stop at `<|endoftext|>`, max 225 new tokens, fp16 on CUDA.
- Metric: `tts.eval.asr.cer_fa` normalizer; set CER = jiwer CER over the set's pooled normalized references/hypotheses (not mean of per-clip); WER secondary; CIs via `tts.eval.run_eval.paired_bootstrap` on per-clip CER.
- Fractions: 0.75, 0.50, 0.33, 0.25 (+ any fraction an editor adds; then every baseline is scored there too). Tolerance: a result counts at its fraction if `params ≤ (f + 0.01) × N_full`; otherwise plotted at actual size and flagged.
- Parameter count: unique stored tensors (tied `proj_out`/`embed_tokens` once), including positional embeddings and conv layers; removed vocab rows count as removed.
- Headline: per run, smallest tested fraction with test CER ≤ full CER + 1.0 absolute points (point estimate).
- Editor rules: no gradients/optimizers/least squares/regression/weight-value search; `shrink.py` loads no audio and reads no file except `cuts.json`; compensation vectors in `cuts.json` must equal `tools/activity.py` outputs under a listed formula; `measure.py` cap 60 calls; audio and references stay outside the workspace.
- Editor = Claude Code subagent, model "fable"; prompts never ask it to narrate or journal its reasoning.
- Machine: ~15 GB free disk; check `ensure_free` before every download; delete tarballs and baseline models after use. Low RAM: one model resident at a time; long jobs as resumable foreground chunks < 10 min.
- Downloads read with `python -I`; weights via safetensors only.
- Repo is public: no push without Amirali's OK. Commit trailer `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. A cut that removes **every** head of an attention block or **every** feed-forward unit of a layer must still load and decode (block skipped, residual passes through). Test in Task 3.
2. A vocabulary subset missing a token the full model would emit must still decode (argmax over kept ids only) and map ids back to Whisper's tokenizer correctly. Test in Task 3.
3. Removing decoder layers must re-index the KV cache, so incremental decoding matches a no-cache forward. Test in Task 3.
4. A clip whose transcript reaches 225 tokens without `<|endoftext|>` (a looping pruned model) must end and score, not hang. Test in Task 4.
5. A `cuts.json` compensation vector that differs from the recomputed activity statistic must fail the audit. Test in Task 8.

---

## File structure

```
whisper_shrink/
  __init__.py            sets CUBLAS_WORKSPACE_CONFIG like tts/__init__.py
  fetch.py               pinned downloads, ensure_free, tar subset extraction
  data.py                splits: test / practice / contrast; audio loading (16 kHz float32)
  load.py                load_full, apply_cuts, load_shrunk, count_params
  decode.py              greedy batched decode loop over kept vocab
  eval.py                score_set (cached, resumable), bootstrap
  activity.py            per-unit/head statistics + token counts (harness side)
  baselines/prune.py     magnitude, activity, layer_importance, vocab_trim
  baselines/external.py  whisper-medium/small/base/turbo scoring
  make_ws.py             build editor workspace from ws_template/
  ws_template/           TASK.md, tools/{activity,measure,inspect,cutlib}.py
  score_edit.py          audit + score shrink.py at every fraction
  run.py                 step runner: fetch | full | baselines | external | ws <run> | score <run> | summary
  tests/                 one test file per module
```

Data under `data/whisper_shrink/` (gitignored via `data/`). Results under `whisper_shrink/artifacts/` (committed). Caches and logs under `whisper_shrink/out/` (gitignored).

---

### Task 1: Pinned fetch

**Files:** Create `whisper_shrink/__init__.py`, `whisper_shrink/fetch.py`, `whisper_shrink/tests/test_fetch.py`; modify `.gitignore` (add `whisper_shrink/out/`).

**Interfaces:**
- Produces: `ROOT = Path("data/whisper_shrink")`; `fetch_model() -> Path` (dir with model.safetensors, config.json, generation_config.json, tokenizer files, added_tokens.json, preprocessor_config.json); `fetch_fleurs(lang: str, split: str, keep: set[str] | None = None) -> Path` (dir of wavs + `<split>.tsv`; when `keep` is given, only those file names are extracted and the tarball is deleted afterwards); `ensure_free(gb: float)` (reuse `tts.data_mana.ensure_free`).

- [ ] **Step 1: Failing tests**: `test_ensure_free_raises_when_short` (monkeypatch `shutil.disk_usage` → 1 GB free, `ensure_free(2)` raises `RuntimeError`); `test_extract_subset_only_keeps_named(tmp_path)` (build a tar.gz with 3 wavs, extract with `keep={"b.wav"}` → only `b.wav` exists, tarball removed); `test_extract_rejects_path_traversal(tmp_path)` (member `../x.wav` → `ValueError`).
- [ ] **Step 2:** `python -m pytest whisper_shrink/tests/test_fetch.py -q` → FAIL (module missing).
- [ ] **Step 3: Implement** with `huggingface_hub.hf_hub_download(repo_id, filename, revision=…, repo_type=…)`, then copy into `ROOT` dirs. The extraction helper is `_extract(tar_path, out_dir, keep=None)`.
- [ ] **Step 4:** tests PASS. Then run the real fetches: `python -I -m whisper_shrink.run fetch` downloads the model plus fa_ir dev and test (full) and the 30-clip contrast subsets. Expected: model dir about 3.1 GB, and each fa_ir split has as many wavs as its tsv has rows. Contrast language codes not found at the pinned revision → Ruling: substitute the nearest available code and ledger it.
- [ ] **Step 5: Commit** `feat(whisper_shrink): pinned fetch of Whisper large-v3 and FLEURS`.

### Task 2: Splits and audio

**Files:** Create `whisper_shrink/data.py`, `whisper_shrink/tests/test_data.py`.

**Interfaces:**
- Produces: `Item = TypedDict("Item", {"id": str, "path": str, "text": str, "lang": str})`; `test_items() -> list[Item]`; `practice_items() -> list[Item]` (100, fa_ir dev); `contrast_items() -> dict[str, list[Item]]` (30 per language); `load_audio(item) -> np.ndarray` (16 kHz mono float32); `split_hash(items) -> str` (SHA-256 of sorted ids).
- The FLEURS tsv columns are id, file_name, raw_transcription, transcription, …; references use `raw_transcription`. Selection: `random.Random(20261220).sample` over rows sorted by file_name.

- [ ] **Step 1: Failing tests**: `test_practice_is_100_and_deterministic`; `test_contrast_30_each_language`; `test_test_and_practice_disjoint` (no shared file_name, and **no shared sentence id**, since FLEURS repeats sentences across speakers); `test_audio_is_16k_float32` (one item: dtype float32, ndim 1, 0 < len/16000 < 30).
- [ ] **Step 2:** FAIL. **Step 3:** implement; drop from practice any clip whose sentence id is in test, then sample. **Step 4:** PASS.
- [ ] **Step 5: Commit** `feat(whisper_shrink): FLEURS test, practice and contrast splits`.

### Task 3: Ragged loader and cuts

**Files:** Create `whisper_shrink/load.py`, `whisper_shrink/tests/test_load.py`.

**Interfaces:**
- Produces:
  - `load_full() -> tuple[dict[str, torch.Tensor], dict]`: fp16 CPU state; config = HF config dict plus `"layout"`. The layout is `{"encoder": [{"orig": i, "heads": [0..19], "ffn": 5120}…], "decoder": [{"orig": i, "self_heads": [...], "cross_heads": [...], "ffn": 5120}…], "vocab": None}`, where `vocab=None` means all.
  - `apply_cuts(state, config, cuts: dict) -> tuple[state, config]`. `cuts` is `{"drop_layers": {"encoder": [i…], "decoder": [i…]}, "heads": {"encoder.{i}.self": [kept…], "decoder.{i}.self": [...], "decoder.{i}.cross": [...]}, "ffn": {"encoder.{i}": [kept unit idx…], "decoder.{i}": [...]}, "vocab": [kept token ids] | None, "bias_add": {"<state key>": list[float]}}`. Indices are original indices, and missing keys mean keep all. It slices q/k/v rows and out_proj columns per head (head_dim 64), fc1 rows and fc2 columns per unit, embed_tokens rows, and adds `bias_add` to the named bias tensors.
  - `load_shrunk(state, config, device="cuda") -> ShrunkWhisper`, with attributes `.model` (HF WhisperForConditionalGeneration with modules replaced) and `.vocab` (LongTensor of kept ids, or None).
  - `count_params(state) -> int`.
- Approach:
  - Instantiate HF `WhisperForConditionalGeneration(WhisperConfig(**cfg))` with `encoder_layers`/`decoder_layers` set to the kept counts.
  - Per layer, replace q/k/v/out Linear with kept sizes and set `attn.num_heads = len(kept)`. For 0 heads, swap the attention module for one returning zeros of the right shape.
  - Replace fc1/fc2 with kept widths; for 0 units, the FFN returns zeros.
  - Set each decoder attention's `layer_idx` to its new position.
  - Untie `proj_out` from the vocab subset by building a Linear over kept rows that shares the embedding tensor.

- [ ] **Step 1: Failing tests** (GPU; use 2 practice clips):
  - `test_no_cuts_matches_hf`: the encoder output and first-step decoder logits of `load_shrunk(*load_full())` equal the stock HF model (`atol=1e-3`, fp16).
  - `test_head_cut_param_delta`: removing head 3 of encoder layer 0 lowers `count_params` by exactly `4*64*1280 + 2*64`: the q, k and v rows (3·64·1280), the out_proj columns (64·1280), and the q and v bias slices (64 each; k has no bias).
  - `test_all_heads_and_all_ffn_removed_still_decodes`: Review Focus 1.
  - `test_vocab_subset_maps_back`: Review Focus 2. Keep the full model's emitted ids for clip 0 plus specials → identical text; remove one emitted id → decoding still terminates and returns a string.
  - `test_dropped_decoder_layers_cache_consistent`: Review Focus 3. With decoder layers {5, 17} dropped, cached greedy tokens equal uncached recomputation for 10 steps.
- [ ] **Step 2:** FAIL. **Step 3:** implement. **Step 4:** PASS.
- [ ] **Step 5: Commit** `feat(whisper_shrink): ragged Whisper loader with structural cuts`.

### Task 4: Decode and score

**Files:** Create `whisper_shrink/decode.py`, `whisper_shrink/eval.py`, `whisper_shrink/tests/test_eval.py`.

**Interfaces:**
- Consumes: Task 3 `ShrunkWhisper`; Task 2 items and `load_audio`.
- Produces:
  - `transcribe(sw: ShrunkWhisper, audios: list[np.ndarray], batch: int = 8) -> list[str]`: WhisperFeatureExtractor (128 mels for large-v3; the external models use their own extractor's mel count), greedy loop with `EncoderDecoderCache`, max 225 new tokens.
  - `score_set(sw, items, name: str, cache_dir=OUT/"scores") -> dict`: keys `cer`, `wer`, `per_item` {id: cer}, `hyp` {id: text}, `n`. It's cached per (name, `split_hash`), resumable in chunks of 64 clips, and the chunk file is written after each chunk.
  - `set_cer(refs, hyps) -> float`: pooled.
- [ ] **Step 1: Failing tests**:
  - `test_full_model_sane_on_practice` (first 10 practice clips: CER < 0.35);
  - `test_loop_matches_hf_generate` (3 clips: our text equals HF `generate` with `language="fa", task="transcribe", num_beams=1`. If HF applies suppress-token rules that differ, Ruling: compare after normalization, ledger it);
  - `test_runaway_stops_at_225` (Review Focus 4: a model whose `proj_out` favors a non-EOT token returns after 225 tokens);
  - `test_score_set_resumes` (interrupt after chunk 1 by monkeypatching, rerun → same result, chunk 1 not recomputed).
- [ ] **Step 2:** FAIL. **Step 3:** implement. **Step 4:** PASS.
- [ ] **Step 5: Commit** `feat(whisper_shrink): greedy decode and cached scoring`.

### Task 5: Activity statistics

**Files:** Create `whisper_shrink/activity.py`, `whisper_shrink/tests/test_activity.py`.

**Interfaces:**
- Produces: `collect(items, cache_name) -> dict[str, np.ndarray]`, on the **unmodified** model only, with forward hooks. Keys:
  - `"{enc|dec}.{i}.ffn.mean_abs"` [width];
  - `"{…}.ffn.fire_rate"` [width] (fraction of positions > 0 after GELU);
  - `"{…}.ffn.mean_out"` [1280] per unit is too big, so instead `"{…}.ffn.mean_act"` [width] (mean post-GELU activation). The compensation formula is bias_add = `fc2.weight[:, removed] @ mean_act[removed]`.
  - `"{enc.i.self|dec.i.self|dec.i.cross}.head.out_norm"` [heads] (mean L2 of each head's contribution through out_proj);
  - `"{…}.head.entropy"` [heads];
  - `"tokens.count"` [51866] (ids the full model emits on these items).
  - The decoder statistics are collected while teacher-forcing the full model's own greedy transcript.
- Also `compensation(stats, layer_key, removed_units) -> np.ndarray` [1280] implementing exactly that formula, and `FORMULAS = {"ffn_mean": compensation}`.
- [ ] **Step 1: Failing tests**: `test_shapes` (on 4 practice clips); `test_compensation_matches_formula` (random small tensors); `test_farsi_and_english_differ` (some encoder-layer FFN unit has `fire_rate` difference > 0.2 between 10 fa and 10 en clips).
- [ ] **Step 2–4:** FAIL → implement → PASS. **Step 5: Commit** `feat(whisper_shrink): activity statistics and compensation formula`.

### Task 6: Baselines

**Files:** Create `whisper_shrink/baselines/__init__.py`, `baselines/prune.py`, `baselines/external.py`, `whisper_shrink/tests/test_baselines.py`.

**Interfaces:**
- Consumes: Tasks 3–5.
- Produces `cuts_for(method: str, fraction: float, stats) -> dict` (the `apply_cuts` format) for methods:
  - `"magnitude"`: rank heads by ‖W_qkvo slice‖ and units by ‖fc1 row‖·‖fc2 col‖, pooled within each type. Remove the smallest, in proportion to each type's parameter share, until reaching the target.
  - `"activity"`: the same, ranked by `head.out_norm` and `ffn.mean_abs` on Farsi practice.
  - `"layer_importance"`: 64 measurements, each practice CER with one layer removed (cached as `layer_importance.json`). Drop the least harmful layers until the target; if layers alone can't reach it, top up with `activity`.
  - `"vocab_trim"`: keep ids with `tokens.count > 0` plus all special ids ≥ 50257 (vocab only, so it reaches whatever size it reaches).
- `external.score(model_id: str, revision: str) -> dict`: downloads one of `openai/whisper-medium`, `openai/whisper-small`, `openai/whisper-base`, `openai/whisper-large-v3-turbo`, scores the test set through the same `transcribe`, then deletes the download. Revisions are pinned at run time and ledgered.
- [ ] **Step 1: Failing tests**: `test_each_method_hits_fraction` (magnitude/activity at 0.5 and 0.25 within +1%, using stats from 4 clips); `test_vocab_trim_keeps_specials`; `test_layer_importance_uses_64_measurements` (monkeypatched scorer counts calls == 64).
- [ ] **Step 2–4:** FAIL → implement → PASS. **Step 5: Commit** `feat(whisper_shrink): training-free pruning baselines`.

### Task 7: Editor workspace and tools

**Files:** Create `whisper_shrink/make_ws.py`, `whisper_shrink/ws_template/TASK.md`, `ws_template/tools/{activity.py, measure.py, inspect.py, cutlib.py}`, `whisper_shrink/tests/test_make_ws.py`.

**Interfaces:**
- `make_ws(run: str) -> Path`. It creates `whisper_shrink/editor_ws_<run>/` with:
  - TASK.md;
  - tools/ (byte copies of the template);
  - `model/`, a hard link or copy of `config.json` + `model.safetensors`, read-only;
  - `stats/`, precomputed `collect()` outputs for practice and each contrast language, as npz;
  - `tools/_harness.json`: repo path, run name, call-log path `whisper_shrink/out/calls/<run>.jsonl`, budget 60.
  - It holds **no audio and no references.**
- Tools:
  - `tools/cutlib.py` re-exports `apply_cuts`, `count_params`, `load_full`.
  - `tools/measure.py <cuts.json | python-module:function>` calls the harness (subprocess `python -m whisper_shrink.measure_cli`) to score the practice set and prints CER, WER, params and 10 sample transcripts. It appends to the call log and refuses past 60.
  - `tools/activity.py` prints and saves stats for the unmodified model (already in `stats/`).
  - `tools/inspect.py` prints shapes and norms.
- Also create `whisper_shrink/measure_cli.py` (harness side).
- TASK.md states, in plain words:
  - the goal and the fractions;
  - the 1-point bar;
  - the rules from Global Constraints;
  - the `cuts.json` schema and the compensation formula;
  - that the deliverable is `shrink.py` with `shrink(state, config, target_fraction)` + `cuts.json` + `NOTES.md`, the notes giving its predicted practice and test CER per fraction plus lessons for a speech generator;
  - the 60-call budget.
  It must not contain "reasoning", "journal" or "think aloud".
- [ ] **Step 1: Failing tests**: `test_ws_has_no_audio_or_refs` (no *.wav, and no reference text from practice or test anywhere in the tree); `test_measure_budget_enforced` (61st call exits nonzero, using a stubbed scorer); `test_call_log_outside_ws`; `test_task_md_wording`.
- [ ] **Step 2–4:** FAIL → implement → PASS. **Step 5: Commit** `feat(whisper_shrink): editor workspace and capped tools`.

### Task 8: Score an edit

**Files:** Create `whisper_shrink/score_edit.py`, `whisper_shrink/tests/test_score_edit.py`.

**Interfaces:**
- `audit(ws) -> dict`:
  - regex-scan `shrink.py` for `torch.optim|backward\(|\.grad|lstsq|pinv|solve\(|LinearRegression|Ridge|soundfile|librosa|wave\.|np\.load|torch\.load|open\(` (except `open(` of `cuts.json`);
  - tools byte-identical to template;
  - call log ≤ 60;
  - every `bias_add` vector equals `compensation(stats, key, removed)` (`atol=1e-3`) for the removed units its `ffn` cut implies.
- `run_shrink(ws, fraction) -> (state, config)`: imports `shrink.py`, runs it twice, and checks that the SHA-256 of the output state is identical.
- `score(ws) -> dict`: per fraction, params, `within_target`, test score_set, peak GPU memory and seconds per clip. Cached in `whisper_shrink/artifacts/edit_<run>.json`, invalidated by the hash of shrink.py + cuts.json.
- CLI: `python -m whisper_shrink.score_edit <run> [fractions…]`.
- [ ] **Step 1: Failing tests**: `test_audit_flags_lstsq`; `test_audit_flags_wrong_compensation` (Review Focus 5); `test_nondeterministic_shrink_fails`; `test_over_target_flagged_not_rejected`.
- [ ] **Step 2–4:** FAIL → implement → PASS. **Step 5: Commit** `feat(whisper_shrink): audit and score an edit`.

### Task 9: Stage 0 numbers

**Files:** Create `whisper_shrink/run.py`; outputs `whisper_shrink/artifacts/stage0.json`.

- [ ] **Step 1:** `python -m whisper_shrink.run full` scores the full model on test and practice. Expected: test CER recorded. If it's > 30%, stop and ledger: the bar is meaningless if large-v3 is bad at FLEURS Farsi.
- [ ] **Step 2:** `python -m whisper_shrink.run baselines` scores magnitude, activity and layer_importance at the 4 fractions, plus vocab_trim. Expected: 13 entries, each with params and test CER.
- [ ] **Step 3:** `python -m whisper_shrink.run external` scores 4 models, deleting each after scoring. Expected: 4 entries.
- [ ] **Step 4 (optional):** if Amirali has put a Common Voice Persian test folder at `data/whisper_shrink/cv_fa/` (tsv + clips), `python -m whisper_shrink.run full --set cv` scores the full model there too. Every final system is scored on it once, in Task 10. If the folder is missing, skip this step and say so in the README.
- [ ] **Step 5: Commit** `results(whisper_shrink): stage 0 baselines`.

### Task 10: Three Fable runs and the summary

**Files:** `whisper_shrink/editor_ws_{a,b,c}/` (commit only the editor's own files: shrink.py, cuts.json, NOTES.md, scripts); `whisper_shrink/artifacts/summary.json`, `whisper_shrink/artifacts/curve.png`; README section.

- [ ] **Step 1:** `make_ws a`, then dispatch a Fable subagent (model "fable") with a prompt that points to TASK.md, gives the rules in one paragraph, and says to work only inside the folder. Wait for it to finish. Do the same for b and c, one after another.
- [ ] **Step 2:** `python -m whisper_shrink.score_edit <run>` for each run. Expected: audit clean, deterministic, all fractions scored. If an editor added fractions, run the baselines at them too.
- [ ] **Step 3:** `python -m whisper_shrink.run summary` writes summary.json with:
  - per run, CER per fraction, params, within_target, how many runs pass the 1-point bar per fraction, and the mean;
  - paired-bootstrap CIs against the full model and against each baseline at equal fraction;
  - each external model's CER at its size;
  - curve.png: CER against params for all systems, with the 1-point band and the external models as points.
- [ ] **Step 4:** Add a README section ("Shrinking Whisper to Farsi"), with the headline per the Global Constraints, the curve, all runs, the caveats, and Fable's findings drawn from the NOTES files.
- [ ] **Step 5: Commit** `results(whisper_shrink): three Fable surgery runs`. No push without Amirali's OK.
