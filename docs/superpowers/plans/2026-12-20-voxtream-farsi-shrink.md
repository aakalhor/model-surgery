# VoXtream3 → one-voice Farsi by surgery: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Measure how small Claude Fable 5.2 can make VoXtream3 speak Farsi in one fixed voice by structural surgery alone (no training), for Target 1 (Farsi with English words) and Target 2 (pure Farsi), against training-free pruning baselines.

**Architecture:**
- Package `tts_shrink/` mirrors `whisper_shrink/`. The bake-off code stays in `tts_shrink/bakeoff/`.
- **Two environments.** Generation, activity statistics and speaker similarity run in `data/raw/venv_vox` (VoXtream3 is importable only there). Recognizers run in the main environment. They talk through files: the venv side writes wavs plus a JSON manifest; the main side reads them and writes scores.
- A single `install(g, state, config)` puts any cut state into a loaded `SpeechGenerator`. Every system, the full model included, goes through it.
- Fable works in a template workspace whose capped `measure.py` is the only way to run a modified model.

**Tech Stack:** Python 3.10, torch 2.12+cu130, voxtream 0.3.0 (venv_vox), torchtune (venv_vox), transformers 5.8.1 (main), safetensors, numpy, jiwer, soundfile, pytest.

**Spec:** `docs/superpowers/specs/2026-12-20-voxtream-farsi-shrink-design.md`

## Global Constraints

- Model: `herimor/voxtream3` rev `85b52c66842b2b6547455be1c258a25d306b09b4` at `data/raw/voxtream3/` (Mimi rev in `MIMI_REVISION`). Loaded via `tts_shrink/bakeoff/vox_setup.py` (pinned ReDimNet2 source, safe `torch.load`, bundled espeak). Safetensors or `weights_only=True` only.
- Voice: `data/raw/voxtream3_prompts/fa/female.flac` (CC BY), encoded once to `data/tts_shrink/voice.pt`.
- Generation for every system: `voice.pt` as `prompt_encoding`, VoXtream3 default sampling, `torch.manual_seed(1000 + i)` for sentence i (draw d adds `10000*d`), default rate, non-streaming text, `language="fa"`; English words as Latin letters in raw text, tagged by VoXtream3's `LanguageDetector`.
- Fixed-voice cut (before the study): remove Mimi encoder, encoder transformer, downsample, ReDimNet2, the 31 `rvq_rest` codebooks, `mog_codebooks` levels 4–31. `N_fixed` = its exact parameter count; every fraction is of `N_fixed`. Must reproduce the full model's audio bit-for-bit for the same seed.
- Sentences:
  - Farsi test = 150 FLEURS `fa_ir` test sentences, 6–25 words, seed 20261222.
  - Farsi practice = 40 FLEURS `fa_ir` dev sentences, excluding the 20 bake-off sentences and the Whisper practice set.
  - English-in-Farsi = 70 sentences in `tts_shrink/data/code_switch.json`, split 50 test / 20 practice by seed 20261223, only after Amirali has checked them.
  - Contrast = 30 FLEURS dev sentences each of `en_us`, `tr_tr`, `hi_in`.
- Metrics:
  - **Farsi CER:** `tts.eval.asr.PersianASR("whisper")` + `cer_fa`, pooled characters per set.
  - **English hit rate:** `data/whisper_shrink/whisper-large-v3`, no forced language. A word is a hit if its Latin form, or one of its listed Persian spellings, appears in the normalized transcript.
  - **Speaker similarity:** ReDimNet2 cosine between clip and prompt.
  - **Bootstrap:** `tts.eval.run_eval.paired_bootstrap` on per-sentence values.
- Fractions: 0.75, 0.50, 0.33, 0.25 of `N_fixed`, plus any fraction an editor adds (then every baseline is scored there too). A result counts at f if `params ≤ (f + 0.01) × N_fixed`; otherwise plotted at its real size and flagged.
- Parameter count: unique stored tensors and buffers the fixed-voice system reads at generation time, added bias vectors included.
- Pass bar (per run, point estimates, against the full fixed-voice model on the same test sentences): CER ≤ full + 1.0 point; mean speaker similarity ≥ full − 0.05; Target 1 only, English hit rate ≥ full − 10 points, unless the full model's hit rate is < 60%, in which case it's reported, dropped from the rule, and flagged.
- Noise floor: the full model scored with seed-offset draws d = 0, 1, 2. If the largest gap between draws on any measure exceeds half that measure's bar, every test evaluation uses 2 draws (d = 0, 1) and the rule uses the mean.
- Editor rules:
  - no gradients, optimizers, least squares, regression or weight-value search;
  - `shrink.py` loads no audio and reads no file except `cuts.json`;
  - the only compensation is the mean-fold formula, recomputed by the scorer;
  - `measure.py` is capped at 60 calls, logged outside the workspace;
  - no audio, recognizers or test sentences in the workspace;
  - Editor = Claude Code subagent, model "fable"; prompts never ask it to narrate or journal its reasoning.
- Machine:
  - About 7 GB of free disk. Check `ensure_free(2.0)` before writing clips, and delete scored clips except the listening set.
  - Low RAM: one model resident per process; jobs run as resumable foreground chunks under 10 min.
- Repo is public: no push without Amirali's OK. Commit trailer `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. A cut removing **every** head of an attention block, or **every** MLP unit of a layer, in any of the four transformers or the palette trunk must still generate: the block is skipped and the residual passes through. Test in Task 3.
2. Removing palette components must keep sampling valid: the softmax runs only over kept components, and a sampled index maps to the right `proj_mus`/`low_mat` rows. Test in Task 3.
3. Dropping layers or KV groups must leave the KV caches consistent: `setup_caches` is re-run after install, and streaming generation equals non-streaming for the same seed. Test in Task 3.
4. A pruned model that never emits end-of-speech must stop at a length cap (3× the full model's duration for that sentence, at most 40 s), then be scored, not hang. Test in Task 4.
5. A `cuts.json` compensation vector that differs from the recomputed statistic must fail the audit. Test in Task 8.

---

## File structure

```
tts_shrink/
  __init__.py, bakeoff/             (exist)
  paths.py          DATA=data/tts_shrink, OUT=tts_shrink/out, ART=tts_shrink/artifacts, VENV python path, ensure_free
  sentences.py      test / practice / contrast / code-switch sets   (main env, no torch)
  data/code_switch.json             70 drafted sentences, English words + Persian spellings
  vox.py            [venv] load_generator, fixed-voice strip, voice.pt, generate_set CLI
  load.py           [venv] load_full_state, layout, apply_cuts, count_params, install
  activity.py       [venv] collect stats on the unmodified model, compensation formula
  spk.py            [venv] speaker similarity CLI
  score.py          [main] Farsi CER, English hits on a clip folder
  eval.py           [main] evaluate(): venv generate → venv spk → main score; cached, resumable
  baselines/prune.py  magnitude, activity, layer_importance, palette_trim
  baselines/kokoro.py Fable-edited Kokoro run b on the test sentences
  make_ws.py, ws_template/{TASK.md, tools/{activity,measure,inspect,cutlib}.py}, measure_cli.py
  score_edit.py     audit + score shrink.py at every fraction
  run.py            steps: voice | floor | full | pilot | baselines | kokoro | ws | score | summary | listen
  tests/            test files per module; venv tests marked @pytest.mark.vox and run with the venv python
```

Data and clips go under `data/tts_shrink/` (gitignored). Results go under `tts_shrink/artifacts/` (committed). Logs and caches go under `tts_shrink/out/` (gitignored).

Test commands:
- main: `python -m pytest tts_shrink/tests -m "not vox" -q`
- venv: `PYTHONPATH=. data/raw/venv_vox/Scripts/python.exe -m pytest tts_shrink/tests -m vox -q`

---

### Task 1: Sentence sets

**Files:** Create `tts_shrink/paths.py`, `tts_shrink/sentences.py`, `tts_shrink/data/code_switch.json`, `tts_shrink/tests/{conftest.py,test_sentences.py}`.

**Interfaces:**
- Produces `Sent = TypedDict(id: str, text: str, en: list[{"word": str, "fa": list[str]}])`, where `en` is empty for pure Farsi. Functions:
  - `test_fa() -> list[Sent]` (150);
  - `practice_fa() -> list[Sent]` (40);
  - `contrast() -> dict[str, list[Sent]]` (en_us/tr_tr/hi_in × 30);
  - `cs_test()`, `cs_practice()` (50/20). These raise `NotChecked` until `code_switch.json` has `"checked_by": "Amirali"`.
  - `set_hash(sents) -> str`.
- Uses `whisper_shrink.data._rows` for FLEURS text, and the bake-off's `sentences.json` for exclusions.
- `code_switch.json`: `{"checked_by": null, "sentences": [{"text", "en": [{"word", "fa": [...]}]}…70]}`. Claude drafts it: natural Farsi, 1–3 English words each (tech, work, everyday names), Latin letters, each with 1–3 common Persian spellings.
- [ ] **Step 1: Failing tests:**
  - `test_sizes` (150 / 40 / 30×3);
  - `test_disjoint` (test ∩ practice ∩ bake-off ∩ Whisper practice = ∅);
  - `test_deterministic` (two calls, same `set_hash`);
  - `test_cs_gated` (NotChecked while `checked_by` is null);
  - `test_cs_schema` (70 entries, each `en` word occurs verbatim in `text`, each has ≥ 1 Persian spelling).
- [ ] **Step 2–4:** FAIL → implement and draft the 70 sentences → PASS (`test_cs_gated` passes; the split tests use a temp copy with `checked_by` set).
- [ ] **Step 5: Commit** `feat(tts_shrink): sentence sets and drafted English-in-Farsi sentences`. Then send Amirali the path to `code_switch.json` to check; carry on with Tasks 2–8 meanwhile.

### Task 2: Fixed-voice generator

**Files:** Create `tts_shrink/vox.py`, `tts_shrink/tests/test_vox.py` (vox).

**Interfaces:**
- Consumes: `vox_setup.py`'s generator construction (refactor it into a function `build_generator() -> SpeechGenerator`, leaving the bake-off scripts working).
- Produces:
  - `make_voice() -> Path`: runs `g.encode_prompt(female.flac)`, plus the prompt-frame input embeddings that need `mog_codebooks` levels 4–31, and saves them to `data/tts_shrink/voice.pt`.
  - `strip_fixed_voice(g) -> int`: deletes the listed modules and tensors, patches the prompt-frame path to read the cached embeddings, and returns `N_fixed`.
  - `generate_set(g, sents, out_dir, draw=0, cap=None) -> list[dict]`: writes `<id>.wav` (24 kHz) and returns a manifest of {id, audio_s, gen_s, stopped_by_cap}.
  - CLI `python -m tts_shrink.vox gen --system <name> --set <set> [--cuts path] [--draw d]` writes clips to `data/tts_shrink/clips/<system>/<set>/d<d>/` and `manifest.json`.
- [ ] **Step 1: Failing tests:**
  - `test_fixed_voice_bit_identical`: 3 practice sentences, full model with the path prompt vs stripped model with `voice.pt`, same seeds → identical sample arrays;
  - `test_n_fixed_range`: 480M < N_fixed < 520M, with the value printed;
  - `test_removed_modules_absent`: no `mimi.encoder`, `mimi.encoder_transformer`, `mimi.downsample`, speaker encoder, or `rvq_rest` codebooks left in the system.
- [ ] **Step 2–4:** FAIL → implement → PASS. Record N_fixed in the ledger.
- [ ] **Step 5: Commit** `feat(tts_shrink): fixed-voice VoXtream3 and set generation`.

### Task 3: Layout, cuts and install

**Files:** Create `tts_shrink/load.py`, `tts_shrink/tests/test_load.py` (vox).

**Interfaces:**
- Produces:
  - `load_full_state() -> tuple[dict[str, Tensor], dict]`: the fixed-voice state (generator + Mimi decoder parts), with config = `{"layout": …}`.
  - The layout is:
    - `{"phone_former"|"temp_former"|"dep_former": [{"orig": i, "kv": [0..g-1], "q": {kv: [q idx…]}, "mlp": W}…]`;
    - `"mimi_tr": [{"orig": i, "heads": [...], "mlp": 2048}…]`;
    - `"mog": {"trunk": [{"orig": i, "mlp": 4096}…], "components": [...], "rank": [0..63]}`;
    - `"phone_rows": [...]`, `"lang_rows": [...]`.
  - `apply_cuts(state, config, cuts) -> (state, config)`. `cuts`:
    - `{"drop_layers": {part: [orig…]}`
    - `"kv": {"part.i": [kept kv…]}`
    - `"q": {"part.i": [kept q…]}`
    - `"heads": {"mimi_tr.i": [...]}`
    - `"mlp": {"part.i" | "mimi_tr.i" | "mog.trunk.i": [kept unit…]}`
    - `"mog_components": [...]`, `"mog_rank": [...]`
    - `"phone_rows": [...]`, `"lang_rows": [...]`
    - `"bias_add": {"<module path>": list[float]}}`
    - Original indices throughout; a missing key keeps all.
    - Slicing rules:
      - gated MLP: rows of w1/w3, columns of w2 (palette trunk: gate/up/down);
      - grouped attention: head_dim 64. q rows per kept query head; k/v rows per kept group; output_proj columns per kept query head. A kept query head must belong to a kept group.
      - Mimi `in_proj_weight`: thirds sliced per head; `out_proj` columns per head;
      - components: rows of `proj_logits`, 64-row blocks of `proj_mus`, entries of `low_mat`;
      - rank: rows within each `proj_mus` block, last dim of `low_mat`.
  - `count_params(state) -> int`.
  - `install(g, state, config) -> None`: resizes modules in place (Linear sizes, `num_heads`, `num_kv_heads`, `MoGHead.num_components` and `low_rank`, layer lists), loads tensors, maps phoneme and language ids through the kept rows, adds a bias Parameter wherever `bias_add` names one, then re-runs `setup_caches`, `prepare_mog_decoding` and any CUDA-graph capture. A block with 0 heads or 0 units becomes a zero-output module.
- [ ] **Step 1: Failing tests** (2 practice sentences each):
  - `test_no_cuts_identical`: install of the unmodified state gives the same audio as Task 2's stripped model;
  - `test_query_head_param_delta`: removing query head 5 of `temp_former.0` lowers `count_params` by exactly `2*64*1024`;
  - `test_all_heads_all_units_removed_still_generates` (Review Focus 1, one layer of each transformer and one trunk layer);
  - `test_component_cut_samples_kept_only` (Review Focus 2: keep components {0..99}; the index of every sampled frame is in the kept set after mapping, and generation finishes);
  - `test_layer_drop_stream_matches_batch` (Review Focus 3: drop `temp_former` {3, 7} and `mimi_tr` {2}; streaming text input and whole-text input give the same audio);
  - `test_bias_add_changes_output`.
- [ ] **Step 2–4:** FAIL → implement → PASS.
- [ ] **Step 5: Commit** `feat(tts_shrink): structural cuts and install for VoXtream3`.

### Task 4: Scoring and evaluate

**Files:** Create `tts_shrink/spk.py` (venv), `tts_shrink/score.py`, `tts_shrink/eval.py`, `tts_shrink/tests/test_score.py`, `tts_shrink/tests/test_spk.py` (vox).

**Interfaces:**
- `spk.py` CLI `python -m tts_shrink.spk <clip_dir>` writes `spk.json` {id: cosine} using the pinned ReDimNet2.
- `score.py`:
  - `farsi_cer(clip_dir, sents) -> dict` returns {cer, per_item, hyp}; clips over 28 s are cut as in `bakeoff/score_demo.py`;
  - `english_hits(clip_dir, sents) -> dict` returns {rate, per_item, hyp}, using Whisper large-v3 `generate` with no language and the normalizer;
  - `hit(word, fa_spellings, transcript) -> bool`.
- `eval.py`: `evaluate(system: str, set_name: str, cuts: Path | None, draws: list[int]) -> dict` returns {cer, spk, en_rate?, per_item, rtf, first_audio_s, peak_mem_mb, params, file_mb, n_capped}. `file_mb` is the size of the saved cut state.
  - It runs the venv `vox gen` then the venv `spk` as subprocesses, then scores in-process. Cached in `tts_shrink/out/scores/<system>__<set>__<cuts hash>__d<draws>.json`, and resumable per draw.
  - Clips are deleted after scoring unless `keep=True`.
  - The generation cap is per sentence: 3 × the full model's d0 duration, at most 40 s.
- [ ] **Step 1: Failing tests:**
  - `test_hit_latin_and_persian` (`hit("meeting", ["میتینگ"], "یک میتینگ داشتیم")` is True; `hit("Friday", [], "next friday.")` is True; `hit("Friday", [], "فردا")` is False);
  - `test_farsi_cer_on_bakeoff_clips` (VoXtream3 female bake-off clips: CER < 0.06);
  - `test_cap_stops` (Review Focus 4: a generator stub that never ends stops at the cap and the manifest says `stopped_by_cap`);
  - `test_evaluate_cached` (a second call doesn't spawn subprocesses);
  - `test_spk_prompt_self` (vox: prompt against itself > 0.99).
- [ ] **Step 2–4:** FAIL → implement → PASS.
- [ ] **Step 5: Commit** `feat(tts_shrink): scoring and cached evaluation`.

### Task 5: Activity statistics

**Files:** Create `tts_shrink/activity.py`, `tts_shrink/tests/test_activity.py` (vox).

**Interfaces:**
- `collect(sents, cache_name) -> dict[str, np.ndarray]`, on the **unmodified** fixed-voice model, with forward hooks while generating with the standard seeds. Only frames where `frame_has_speech` holds count.
- Keys, for each part P in {phone_former.i, temp_former.i, dep_former.i, mimi_tr.i, mog.trunk.i}:
  - `P.mlp.mean_act`, `P.mlp.mean_abs`, `P.mlp.std`, `P.mlp.fire_rate` [width];
  - `P.head.out_norm`, `P.head.entropy` [heads] (no entropy for the trunk);
  - also `mog.component.count` [1024], `phone_rows.count` [162], `lang_rows.count` [81];
  - with `en_mask=True`, the same keys with an `en.` prefix over frames aligned to English-tagged phonemes (Target 1).
- `compensation(state, stats, part, removed: list[int]) -> np.ndarray` [out_dim] = `W_down[:, removed] @ mean_act[removed]`, where W_down is w2 / down_proj / linear2 of that part. `FORMULAS = {"mlp_mean": compensation}`.
- [ ] **Step 1: Failing tests:**
  - `test_shapes` (4 practice sentences);
  - `test_compensation_formula` (random tensors);
  - `test_farsi_vs_english_differ` (some `phone_former` unit's fire_rate differs by > 0.2 between 10 Farsi and 10 English contrast sentences);
  - `test_component_counts_sum` (sum = number of MoG steps generated).
- [ ] **Step 2–4:** FAIL → implement → PASS.
- [ ] **Step 5: Commit** `feat(tts_shrink): activity statistics and mean-fold compensation`.

### Task 6: Baselines

**Files:** Create `tts_shrink/baselines/{__init__,prune,kokoro}.py`, `tts_shrink/tests/test_baselines.py`.

**Interfaces:**
- `cuts_for(method, fraction, stats, state, config) -> dict` (Task 3 format):
  - `"magnitude"`: heads by ‖q/k/v/o slice‖, units by ‖up row‖·‖down col‖, components by ‖proj_mus block‖·‖low_mat[c]‖. Remove the smallest, in proportion to each type's share of the cuttable parameters, until the fraction is reached.
  - `"activity"`: the same, ranked by `head.out_norm`, `mlp.mean_abs` and `mog.component.count` on Farsi practice (Target 1 adds the `en.` stats with equal weight).
  - `"layer_importance"`: 28 single-layer drops measured on practice (cached in `layer_importance_<target>.json`). Then drop layers cumulatively in order of least harm, measuring after each drop and undoing any drop that raises CER by more than 2 points, until 60 measurements are used or the fraction is reached. Top up with `activity` if needed.
  - `"palette_trim"`: drop components with count 0, unused phoneme rows and language rows. This reaches whatever size it reaches.
- `kokoro.score_test() -> dict`: Fable-edited Kokoro-82M run b (`tts/editor_ws_s1_b/edit.py` via `tts.system.system_from_edit`) on `test_fa()`. Same Farsi CER; no speaker similarity (different voice), marked n/a.
- [ ] **Step 1: Failing tests:**
  - `test_methods_hit_fraction` (magnitude and activity at 0.5 and 0.25 within +1%, using stats from 4 sentences);
  - `test_layer_importance_budget` (stubbed measure: ≤ 60 calls);
  - `test_palette_trim_keeps_used`.
- [ ] **Step 2–4:** FAIL → implement → PASS.
- [ ] **Step 5: Commit** `feat(tts_shrink): training-free baselines and Kokoro reference`.

### Task 7: Editor workspace and tools

**Files:** Create `tts_shrink/make_ws.py`, `tts_shrink/measure_cli.py`, `tts_shrink/ws_template/TASK.md`, `ws_template/tools/{activity,measure,inspect,cutlib}.py`, `tts_shrink/tests/test_make_ws.py`.

**Interfaces:**
- `make_ws(run: str, target: int) -> Path` creates `tts_shrink/editor_ws_t<target><run>/` with:
  - TASK.md, filled for the target, with the full model's practice numbers;
  - tools/ (byte copies of the template);
  - `model/`: a read-only hard link to the shared fixed-voice state file `data/tts_shrink/fixed_state.safetensors` plus `layout.json`;
  - `stats/`: Task 5 outputs for Farsi practice, each contrast language, and (Target 1) English-in-Farsi practice;
  - `tools/_harness.json`: repo, run, target, call log `tts_shrink/out/calls/<ws>.jsonl`, budget 60;
  - for Target 2 only, `prior/` with Target 1's three NOTES.md.
  - No audio, sentence texts, recognizers or `voice.pt`.
- `tools/measure.py <cuts.json | shrink:fraction>` calls `python -m tts_shrink.measure_cli`, which evaluates on practice (+ cs_practice for Target 1). It prints CER, speaker similarity, English hit rate, params and 8 sample transcripts, logs the call, and refuses past 60.
- TASK.md, in plain words:
  - goal, target, fractions, the pass bar;
  - the rules from Global Constraints;
  - the `cuts.json` schema and compensation formula;
  - the deliverable (`shrink.py` + `cuts.json` + `NOTES.md` with predicted numbers per fraction and lessons for a repair stage);
  - the budget;
  - the Whisper lessons (spread statistics, speech frames only, measure parts separately).
  - It must not contain "reasoning", "journal" or "think aloud".
- [ ] **Step 1: Failing tests:**
  - `test_ws_has_no_audio_or_text` (no audio files, and no sentence text from any set anywhere in the tree);
  - `test_measure_budget_enforced` (stubbed scorer: the 61st call exits nonzero);
  - `test_call_log_outside_ws`;
  - `test_task_md_wording`;
  - `test_t2_has_prior_notes`.
- [ ] **Step 2–4:** FAIL → implement → PASS.
- [ ] **Step 5: Commit** `feat(tts_shrink): editor workspace and capped tools`.

### Task 8: Audit and score an edit

**Files:** Create `tts_shrink/score_edit.py`, `tts_shrink/tests/test_score_edit.py`.

**Interfaces:**
- `audit(ws) -> dict`:
  - the regex scan of the Whisper run's `score_edit.py`;
  - tools byte-identical to the template;
  - ≤ 60 logged calls;
  - every `bias_add` equals `compensation(...)` for the units its cuts remove (`atol=1e-3`);
  - lists any other changed tensors.
- `run_shrink(ws, fraction) -> (state, config)` runs twice; the SHA-256 of the output must be identical.
- `score(ws) -> dict`: per fraction, params, `within_target`, test evaluation (Farsi test, + `cs_test` for Target 1), pass flags. Cached in `tts_shrink/artifacts/edit_<ws>.json`, invalidated by the hash of shrink.py + cuts.json.
- CLI `python -m tts_shrink.score_edit <ws> [fractions…]`.
- [ ] **Step 1: Failing tests:**
  - `test_audit_flags_lstsq`;
  - `test_audit_flags_wrong_compensation` (Review Focus 5);
  - `test_nondeterministic_fails`;
  - `test_over_target_flagged_not_rejected`.
- [ ] **Step 2–4:** FAIL → implement → PASS.
- [ ] **Step 5: Commit** `feat(tts_shrink): audit and score an edit`.

### Task 9: Stage 0 numbers

**Files:** Create `tts_shrink/run.py`; outputs `tts_shrink/artifacts/stage0.json`.

- [ ] **Step 1:** `run voice`: builds voice.pt and `fixed_state.safetensors`. Expected: N_fixed recorded.
- [ ] **Step 2:** `run floor`: full model on Farsi test, draws 0, 1, 2. Expected: CER around 1–4% and speaker similarity per draw. Record whether 2 draws are needed (Global Constraints rule).
- [ ] **Step 3:** `run full`: full model on Farsi practice and test with the chosen draws. If the test CER is > 10%, stop and ledger it.
- [ ] **Step 4 (gate):** needs `code_switch.json` checked by Amirali. If it isn't checked yet, ask once and continue with Target 2 baselines meanwhile. Then `run pilot`: the full model on `cs_test`, the English hit rate, the detector's tagging against the hand tags, and the noise-floor draws for the English measures. Expected: hit rate recorded, plus whether the English rule applies.
- [ ] **Step 5:** `run baselines --target 1` and `--target 2`: magnitude, activity and layer_importance at the 4 fractions, plus palette_trim. `run kokoro`.
- [ ] **Step 6: Commit** `results(tts_shrink): stage 0 noise floor, full model, baselines`.

### Task 10: Target 1 Fable runs

- [ ] **Step 1:** `make_ws a 1`, then dispatch a Fable subagent (model "fable"): the prompt points to TASK.md, gives the rules in one paragraph, and says to work only inside the folder. Then b and c, one after another.
- [ ] **Step 2:** `python -m tts_shrink.score_edit t1a` (and t1b, t1c). Expected: audit clean, deterministic, all fractions scored. Run the baselines at any fractions the editors added.
- [ ] **Step 3: Commit** `results(tts_shrink): target 1 surgery runs`. Commit only the editor's own files.

### Task 11: Target 2 Fable runs

- [ ] **Step 1–3:** As in Task 10, with `make_ws <run> 2`. Each workspace gets `prior/` (Target 1 NOTES). Commit `results(tts_shrink): target 2 surgery runs`.

### Task 12: Summary, listening, README

- [ ] **Step 1:** `run summary` writes `tts_shrink/artifacts/summary.json` and the charts, built from the dataviz skill (no dual axes; validated palette):
  - per target and run: CER, speaker similarity and English hit rate per fraction; params; within_target; pass flags; how many runs pass per fraction; the mean;
  - bootstrap CIs against the full model and against each baseline at equal fraction;
  - the noise floor;
  - the Kokoro point;
  - the cost of English (the Target 1 vs Target 2 smallest passing sizes);
  - RTF and first-audio delay;
  - charts: `curve_t1.png` and `curve_t2.png` (CER vs params with the 1-point band) and `spk_t1.png` / `spk_t2.png`.
- [ ] **Step 2:** `run listen`:
  - regenerate the in-scope capability clips (Farsi, rates 2/4/6, ramp, English-in-Farsi for Target 1, long story, streaming) for each run's smallest passing model and the 0.50 models;
  - build a blind page as in `bakeoff/site`, plus a "given up" section with the full model's other-language and other-voice clips;
  - create or update it as an artifact;
  - ratings go into a `ratings` collection.
- [ ] **Step 3:** Add a README section "Shrinking a speech generator to one Farsi voice", with the headline per target, the charts, all runs, the caveats (non-commercial license, ReDimNet2 not independent, noise floor), and Fable's findings drawn from NOTES.
- [ ] **Step 4: Commit** `results(tts_shrink): summary, listening page, README`. No push without Amirali's OK.
