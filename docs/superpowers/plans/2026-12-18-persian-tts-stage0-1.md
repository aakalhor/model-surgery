# Persian TTS by weight editing: Stage 0–1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the fixed test bed (base model, Persian front-end, data splits, scorers, baselines 1–3) and run Stage 1. In Stage 1, Fable 5.2 edits Kokoro-82M v0.19's token tables by reasoning only, and we score it against the baselines.

**Architecture:** A small Python package `tts/`:
- a loader and synthesizer for Kokoro v0.19, run from its official code, vendored after reading;
- a frozen Persian G2P;
- ManaTTS splits;
- ASR-based scorers;
- three baselines, each expressed as a `System` (edited weights + phoneme map).

Fable works in a copied workspace with CLI tools (`synth`, `asr_check`), as in the digit spikes. Its `edit.py` is scored by the same evaluator as the baselines.

**Tech Stack:**
- Python 3.10, PyTorch (CUDA build, approved), transformers 5.8.1, safetensors, soundfile, numpy, pytest 9;
- phonemizer + espeakng_loader (espeak-ng without admin install);
- jiwer, for CER/WER.

**Spec:** `docs/superpowers/specs/2026-12-18-persian-tts-design.md` (approved Dec 18, 2026). Frozen inputs: `tts/persian_sound_guide.md`, `tts/minimal_pairs_test.md` (v1, approved).

**Scope:** This plan covers Stage 0 and Stage 1 only. Stage 2 is triggered by Stage 1's dev-pair failures. Stage 3 needs the CTC-loss sanity check from Task 9 first. Both get their own plan after Stage 1's results, as does the step-by-step report page (spec §8).

## Global Constraints

- Base model: **Kokoro-82M v0.19** (hexgrad, Apache-2.0), the English-only release; one fixed English voicepack for every arm (record which). If v0.19 can't be fetched: v1.0, and **report** non-English symbols already in its vocabulary.
- Weights load only with `torch.load(..., weights_only=True)` or safetensors. If that fails, stop and report; never fall back to unsafe loading.
- Downloads: each into its own new directory under `data/raw/`. Python that reads them runs with `-I`. Third-party code (Kokoro model files) is read before it is vendored, and its commit hash is recorded.
- Disk: about 18 GB free on C:. Before every download, require at least 2 GB to remain after it (`ensure_free`).
- Stage 1 audio for Fable: **5 ManaTTS dev clips, about 30 s total**. Fable never sees test sentences, test pairs or the Whisper scorer.
- `asr_check`: **light CTC model `jonatasgrosman/wav2vec2-large-xlsr-53-persian`**, capped at **30 calls per session**, dev sentences only.
- Final CER: the **Whisper-large-v3 Persian fine-tune `BuzzASR/persian`**. If its license or loading fails: `openai/whisper-large-v3` with `language="fa"`, and record which.
- Test set: **100 ManaTTS sentences**, picked once by seed **20261218**, disjoint from the dev clips and from a reserved Stage 3 pool of at least 10 min.
- Minimal pairs: the 30 pairs in `tts/minimal_pairs_test.md`, in the carrier sentence **«کلمهٔ ___ را بگو»** /kælæme-je ___ rɒ begu/, from gold IPA, bypassing G2P.
- English retention: ASR WER on **50 English sentences** must stay **within 1 point** of the unedited model.
- No gradient updates in Fable's Stage 1. Its `edit.py` loads no audio and is pure and deterministic.
- Never imitate the ManaTTS speaker: no mel or timbre loss against her recordings, and voicepack/decoder/F0 always frozen.
- Editor prompts never ask Fable to narrate, journal or expose its reasoning (a request like that was safeguard-blocked on Dec 18, 2026).
- Guide and pairs are frozen v1. No edits after any result is seen.
- `git commit` locally per task. **Every push needs Amirali's OK.** Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Audio, weights and dataset files stay out of git (`.gitignore`: `tts/out/`, `tts/**/*.wav`, `tts/**/*.npz`, `tts/**/*.pth`, `tts/editor_ws*/weights/`).

## Review Focus

1. **Persian text the front-end doesn't expect:** Arabic ي/ك, ZWNJ, tatweel, diacritics, digits, Latin letters, punctuation. Normalize the letters. Sentences with digits or Latin are excluded from test/dev selection, never silently mis-phonemized. Tests: Task 4 `test_normalize_*`, Task 5 `test_selection_excludes_digits_latin`.
2. **A phoneme map that returns an unknown symbol or an out-of-range token id:** evaluation raises `UnknownSymbolError` naming the symbol, never synthesizes garbage. Test: Task 7 `test_unknown_symbol_raises`.
3. **Input longer than Kokoro's 510-token context:** `synth` raises `ValueError` with the length, and selection keeps sentences ≤ 400 tokens. Tests: Task 2 `test_synth_rejects_too_long`, Task 5 `test_selection_length_cap`.
4. **An `edit.py` that mutates its input or is nondeterministic:** the scorer deep-copies, runs it twice and compares hashes. Test: Task 11 `test_score_rejects_nondeterministic_edit`.
5. **Disk filling during a download:** `ensure_free(gb)` refuses before starting. Test: Task 5 `test_ensure_free_refuses`.

---

### Task 1: GPU PyTorch and espeak-ng without admin

**Files:**
- Create: `tts/__init__.py`, `tts/env_check.py`, `tts/tests/__init__.py`, `tts/tests/test_env.py`
- Modify: `.gitignore` (append the audio/weights patterns from Global Constraints)

**Interfaces:**
- Produces: `env_report() -> dict` with keys `torch`, `cuda` (bool), `gpu` (str|None), `espeak_ok` (bool), `free_gb` (float).

- [ ] **Step 1: Write the failing test** `test_env_report_has_cuda_and_espeak`: asserts `r["cuda"] is True`, that `r["gpu"]` contains `"3070"`, `r["espeak_ok"] is True`, and `r["free_gb"] > 10`.
- [ ] **Step 2: Run** `python -m pytest tts/tests/test_env.py -v`. Expected: FAIL (module missing).
- [ ] **Step 3: Install.**
  - Check free space first.
  - `pip install torch --index-url https://download.pytorch.org/whl/cu128`, the CUDA build matching driver 610; keep the same torch major.minor if available.
  - `pip install phonemizer espeakng_loader jiwer safetensors`.
- [ ] **Step 4: Implement** `env_report()`. `espeak_ok` = phonemizer with `EspeakWrapper.set_library(espeakng_loader.get_library_path())` phonemizes `"hello"` (en-us) to a non-empty string.
- [ ] **Step 5: Run the test.** Expected: PASS. Also rerun `python spike/evaluate_edit.py spike/editor_ws_img5 hoda` and confirm 77.5% is unchanged (the torch swap didn't break the spikes).
- [ ] **Step 6: Commit** `feat(tts): CUDA torch + espeak env check`.

### Task 2: Load Kokoro v0.19 and synthesize

**Files:**
- Create: `tts/kokoro019/` (vendored official v0.19 model code, read first; `SOURCE.md` with repo, commit, license), `tts/kokoro_io.py`, `tts/tests/test_kokoro_io.py`
- Output: `tts/artifacts/model_facts.json`

**Interfaces:**
- Produces:
  - `@dataclass Base: model: torch.nn.Module; vocab: dict[str,int]; voice: torch.Tensor; voice_name: str; table_names: tuple[str,str]; sr: int = 24000`. `table_names` = (PL-BERT token embedding key, text-encoder token embedding key) in `state_dict()`.
  - `load_base(device="cuda") -> Base`
  - `build_from_state(base: Base, state: dict, vocab: dict[str,int]) -> Base`: rebuilds with grown tables if `vocab` has more symbols.
  - `@dataclass SynthOut: audio: np.ndarray (float32, sr 24000); durations: np.ndarray (frames per token); mel: np.ndarray (80×T)`
  - `synth(base: Base, tokens: list[int], speed: float = 1.0) -> SynthOut`
  - `english_ipa(text: str) -> list[str]`: espeak en-us, normalized exactly as v0.19's own preprocessing.
  - `tokens_from_ipa(base: Base, ipa: list[str]) -> list[int]`: raises `UnknownSymbolError(symbol)` (defined here).

- [ ] **Step 1: Write failing tests:**
  - `test_load_base_tables`: both `table_names` exist and have the same row count, equal to `len(vocab)` (or record the true relation in `model_facts.json` and assert that).
  - `test_synth_english_nonsilent`: `synth` on `english_ipa("The birch canoe slid on the smooth planks.")` returns audio of 1.5–6 s with RMS > 0.01, and `len(durations) == len(tokens)`.
  - `test_synth_deterministic`: two calls give identical audio.
  - `test_synth_rejects_too_long`: 511 tokens raise `ValueError` mentioning `511`.
  - `test_build_from_state_grows`: adding one symbol yields tables with +1 row, and English synthesis is byte-identical.
- [ ] **Step 2: Run** `python -m pytest tts/tests/test_kokoro_io.py -v`. Expected: FAIL.
- [ ] **Step 3: Fetch and vendor.**
  - Fetch v0.19 (`kokoro-v0_19.pth`, its voicepack, `models.py`/`plbert.py`/`istftnet.py`/`kokoro.py`) from the HF repo revision that has them, into `data/raw/kokoro019/`.
  - Read the code, then copy the model files into `tts/kokoro019/`.
  - Voice: `af_bella` if present, else the first official voicepack. Record it.
- [ ] **Step 4: Implement** the interfaces above. Write `model_facts.json`: table names and shapes, vocab size, the full symbol list, voice name, commit hash, and parameter count.
- [ ] **Step 5: Run the tests.** Expected: PASS. Listen check: save `tts/out/english_check.wav`; Amirali or Claude confirms it is intelligible English (Claude: English ASR transcript matches with WER < 10%, after Task 6).
- [ ] **Step 6: Commit** `feat(tts): Kokoro v0.19 loader and synth`.

### Task 3: Inventory and row audit

**Files:**
- Create: `tts/inventory.py`, `tts/row_audit.py`, `tts/tests/test_inventory.py`, `tts/tests/test_row_audit.py`
- Data: Harvard sentences (IEEE 1969, public domain), 720 sentences, at `tts/data/harvard.txt` (committed). Lists 1–5 (50 sentences) = **retention set**; lists 6–10 = **editor's English examples**; all 720 = audit corpus.
- Output: `tts/artifacts/row_audit.json`

**Interfaces:**
- Produces:
  - `PERSIAN_PHONEMES: tuple[str,...]` = the guide's inventory: `p b t d k g ʔ ɢ f v s z ʃ ʒ x h tʃ dʒ m n l ɾ r j æ e o ɒ i u`
  - `split_ipa(s: str) -> list[str]`: greedy longest match on `tʃ dʒ` and marks `ˈ ˌ ː`.
  - `retention_sentences() -> list[str]` (50)
  - `editor_english_sentences() -> list[str]` (50)
  - `row_audit(base: Base) -> list[dict]`: per vocab symbol: `symbol, index, english_count, norm_plbert, norm_textenc, nearest_used_symbol, cos_nearest, untrained`.

- [ ] **Step 1: Write failing tests:**
  - `split_ipa("tʃɒj")==["tʃ","ɒ","j"]`
  - `split_ipa("kælæmeje")==["k","æ","l","æ","m","e","j","e"]`
  - `len(retention_sentences())==50`, with retention and editor sets disjoint
  - for every row: `untrained == (english_count == 0)`
  - `english_count` of `"ɹ"` > 0
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement.** `untrained` is defined as **`english_count == 0` over the 720-sentence corpus**. Norms and nearest-neighbour cosine are reported as supporting evidence, not as the criterion.
- [ ] **Step 4: Run them.** Expected: PASS. Then print which of `x ʔ ɢ q ɣ χ ʁ r` are in the vocab and their `untrained` flag. These go in the research log.
- [ ] **Step 5: Commit** `feat(tts): phoneme inventory and row audit`.

### Task 4: Frozen Persian G2P

**Files:**
- Create: `tts/g2p_fa.py`, `tts/tests/test_g2p_fa.py`
- Output: `tts/artifacts/g2p_choice.json`, `tts/artifacts/g2p_spotcheck.md` (for Amirali)

**Interfaces:**
- Produces:
  - `normalize_fa(text: str) -> str`: ي→ی, ك→ک, remove tatweel and harakat, ZWNJ→ZWNJ kept, collapse spaces.
  - `has_digits_or_latin(text: str) -> bool`
  - `g2p(text: str) -> list[str]`: IPA tokens over `PERSIAN_PHONEMES` + `ˈ` + word boundary `" "`.

- [ ] **Step 1: Write failing tests:**
  - `test_normalize_arabic_letters`: `normalize_fa("كتاب علي")=="کتاب علی"`.
  - `test_normalize_strips_tatweel_harakat`.
  - `has_digits_or_latin("سال ۱۴۰۳")` and `("hello سلام")` are True; `("سلام")` is False.
  - `test_g2p_inventory`: every token from `g2p` on 20 fixed dev sentences ∈ `PERSIAN_PHONEMES ∪ {"ˈ"," "}`.
  - `test_g2p_words`: `g2p("کتاب")` stripped of stress == `["k","e","t","ɒ","b"]`; `g2p("خانه")[0]=="x"`; `g2p("سعید")` contains `"ʔ"`.
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Choose.**
  - Try GE2PE (Sharif). Use it only if its license allows research use and it runs on this machine within 2 GB.
  - Otherwise use espeak-ng `fa` via phonemizer, with a symbol map into `PERSIAN_PHONEMES`.
  - Record the choice, version, license, and `ezafe_supported` (does `g2p("کتاب خوب")` contain `e` between `b` and `x`) in `g2p_choice.json`. The Ezafe result is recorded, not asserted.
- [ ] **Step 4: Implement** and run the tests. Expected: PASS.
- [ ] **Step 5:** Write `g2p_spotcheck.md`: 20 dev sentences with their G2P output in IPA, for Amirali to mark errors. G2P errors are reported separately; they do not block.
- [ ] **Step 6: Commit** `feat(tts): frozen Persian G2P front-end`.

### Task 5: ManaTTS splits

**Files:**
- Create: `tts/data_mana.py`, `tts/tests/test_data_mana.py`
- Output: `tts/artifacts/splits.json` (committed: ids, texts, durations); audio under `data/raw/manatts/` (ignored)

**Interfaces:**
- Produces:
  - `ensure_free(gb_needed: float, path="C:/") -> None`: raises `RuntimeError` if `free - gb_needed < 2`.
  - `select_splits(rows: list[dict], seed=20261218) -> dict`, where rows have `id, text, dur`. Returns `{"dev": [5 ids], "test": [100 ids], "pool": [ids ≥ 600 s total]}`, pairwise disjoint.
  - `load_clip(id: str, sr: int) -> np.ndarray`
  - `split_items(name: str) -> list[dict(id, text, ipa)]`

- [ ] **Step 1: Write failing tests:**
  - `test_ensure_free_refuses`: with `gb_needed` = free − 1, it raises.
  - `test_selection_disjoint_and_sized`: dev durations total 25–40 s, each dev clip 4–9 s, test clips 3–12 s, pool ≥ 600 s.
  - `test_selection_excludes_digits_latin`.
  - `test_selection_length_cap`: every selected item has ≤ 400 tokens after `g2p`.
  - `test_selection_deterministic`: the same seed gives the same ids.
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement** with synthetic rows in the tests. Then download the fewest ManaTTS parquet shards that cover dev + test + pool (calling `ensure_free` before each shard), into `data/raw/manatts/`. Read them with `python -I`.
- [ ] **Step 4: Run the tests.** Expected: PASS. Write `splits.json`.
- [ ] **Step 5: Commit** `feat(tts): ManaTTS dev/test/pool splits`.

### Task 6: ASR scorers

**Files:**
- Create: `tts/eval/__init__.py`, `tts/eval/asr.py`, `tts/tests/test_asr.py`
- Models (safetensors only), each in its own `data/raw/<model>/` dir:
  - CTC: `jonatasgrosman/wav2vec2-large-xlsr-53-persian`;
  - Whisper: `BuzzASR/persian` (fallback per Global Constraints);
  - English: `facebook/wav2vec2-base-960h`.

**Interfaces:**
- Produces:
  - `class PersianASR(kind: Literal["ctc","whisper"])` with `.transcribe(audio: np.ndarray, sr: int) -> str`
  - `class EnglishASR` with `.transcribe(audio, sr) -> str`
  - `cer_fa(ref: str, hyp: str) -> float`: both sides through `normalize_fa`, punctuation removed, ZWNJ→space, then jiwer CER.
  - `wer_en(ref, hyp) -> float`: lowercase, no punctuation.

- [ ] **Step 1: Write failing tests:**
  - `cer_fa("سلام","سلام")==0`
  - `cer_fa("كتاب","کتاب")==0`
  - `cer_fa("می‌روم","می روم")==0`
  - `wer_en("Hello, world.","hello world")==0`
  - `test_ctc_real_dev_ceiling`: mean CTC CER on the 5 real dev clips < 0.25
  - `test_english_asr_on_kokoro`: WER on `tts/out/english_check.wav` < 0.10
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement.** Resample to 16 kHz. Whisper is forced to `language="fa", task="transcribe"`, fp16 on CUDA.
- [ ] **Step 4: Run them.** Expected: PASS. Record the model ids and revisions in `tts/artifacts/asr_models.json`.
- [ ] **Step 5: Commit** `feat(tts): Persian and English ASR scorers`.

### Task 7: Systems and the evaluator

**Files:**
- Create: `tts/system.py`, `tts/eval/pairs.py`, `tts/eval/run_eval.py`, `tts/tests/test_system.py`, `tts/tests/test_eval.py`

**Interfaces:**
- Consumes: `Base`, `build_from_state`, `synth`, `tokens_from_ipa`, `UnknownSymbolError` (Task 2); `split_items` (Task 5); ASR classes (Task 6).
- Produces:
  - `PhonemeMap = Callable[[list[str]], list[int]]`
  - `@dataclass System: name: str; base: Base; phoneme_map: PhonemeMap`
  - `system_from_edit(base: Base, edit_fn) -> System`: calls `edit_fn(copy.deepcopy(state_dict), dict(vocab))` → `(state, vocab, phoneme_map)`.
  - `load_pairs() -> list[Pair]`, where `Pair(idx, contrast, a_word, a_ipa, b_word, b_ipa)` is parsed from `tts/minimal_pairs_test.md`.
  - `evaluate(system: System, scorer: Literal["whisper","ctc"]="whisper", out_dir: Path|None=None) -> dict` with keys `cer_test`, `cer_test_per_item`, `pairs_acc`, `pairs_acc_by_contrast`, `en_wer`, `en_wer_base`, `en_ok`. Writes the wavs if `out_dir` is set.
  - `reference_points() -> dict`: `cer_real` (Whisper on the real test recordings, the ceiling).

- [ ] **Step 1: Write failing tests:**
  - `test_load_pairs`: 30 pairs; pair 1 == ("x/k", "خار", "xɒr", "کار", "kɒr").
  - `test_unknown_symbol_raises`: a map emitting `"ʡ"` → `evaluate` raises `UnknownSymbolError` naming `ʡ`.
  - `test_pair_decision_rule` (unit test, with a fake ASR returning a fixed string): for each pair, both carrier sentences are synthesized; `correct` iff `cer_fa(carrier(true_word), hyp) < cer_fa(carrier(other_word), hyp)`, and a tie counts as wrong.
  - `test_en_ok_threshold`: `en_ok == (en_wer - en_wer_base <= 0.01)`.
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement.** Pair words go into the carrier from gold IPA: the carrier's own IPA is `kælæmeje ˈ___ rɒ begu`, built with `split_ipa`, no G2P. Test sentences use `split_items("test")[i]["ipa"]`.
- [ ] **Step 4: Run them.** Expected: PASS.
- [ ] **Step 5: Commit** `feat(tts): systems and evaluator`.

### Task 8: Baselines 1 (naive map) and 2 (closed-form)

**Files:**
- Create: `tts/baselines/__init__.py`, `tts/baselines/naive.py`, `tts/baselines/closed_form.py`, `tts/tests/test_baselines.py`

**Interfaces:**
- Consumes: `row_audit` (Task 3), `System` (Task 7).
- Produces:
  - `naive_system(base) -> System`. Each Persian symbol maps to itself if it is in vocab with `english_count > 0`. Otherwise it uses `NAIVE_FALLBACK = {"x":"k","ɢ":"g","ʔ":"","r":"ɹ","ɾ":"ɹ","ɒ":"ɑ","e":"ɛ","o":"ɔ"}`, where `""` drops the phoneme.
  - `FEATURES: dict[str, np.ndarray]`: binary articulatory features (place ×8, manner ×6, voiced, rounded, height ×3, backness ×3, consonant/vowel) for every English-used symbol and every `PERSIAN_PHONEMES` member.
  - `closed_form_system(base) -> System`: ridge from FEATURES to the rows in both tables, fit on English-used symbols only. λ is chosen by leave-one-out on those English rows. Predicted rows are written for Persian symbols with no English-used row (new rows are appended if the symbol is absent from vocab).

- [ ] **Step 1: Write failing tests:**
  - `naive_system` maps `split_ipa("xɒr")` and `split_ipa("kɒr")` to identical token lists (the naive map can't tell خار from کار, by design).
  - `closed_form_system` keeps every English-used row bit-identical.
  - The predicted `x` row is not equal to the `k` row.
  - Leave-one-out mean cosine on English rows is > 0 (logged).
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run them.** Expected: PASS.
- [ ] **Step 5: Commit** `feat(tts): naive and closed-form baselines`.

### Task 9: Baseline 3 (equal-data gradient fit of new rows)

**Files:**
- Create: `tts/baselines/grad_rows.py`, `tts/tests/test_grad_rows.py`

**Interfaces:**
- Consumes: `closed_form_system` (start point), `split_items("dev")`, `load_clip`, CTC model (Task 6).
- Produces: `grad_rows_system(base, steps=300, lr=1e-2, seed=0) -> System`. Trainable: **only** the rows `closed_form_system` wrote (both tables). Everything else is frozen.

- [ ] **Step 1: Write failing tests:**
  - `test_only_new_rows_change`: after 5 steps, every other parameter is bit-identical.
  - `test_loss_decreases`: mean CTC loss over the 5 dev clips at step 50 < at step 0.
  - `test_english_sanity`: the same procedure, run on 5 Harvard editor-English sentences with 3 English rows re-initialised to zero, lowers English CTC loss (the English-first check of the loss path required by the spec).
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement.**
  - Loss = CTC of the frozen Persian wav2vec2 on synthesized 16 kHz audio against the clip's normalized transcript (characters).
  - Durations come from the model's own predictor. There is no audio-to-audio or timbre loss.
  - Seeds are fixed.
- [ ] **Step 4: Run them.** Expected: PASS.
- [ ] **Step 5: Commit** `feat(tts): equal-data gradient-row baseline`.

### Task 10: Stage 1 editor workspace and tools

**Files:**
- Create: `tts/make_ws.py`, `tts/ws_template/TASK.md`, `tts/ws_template/tools/synth.py`, `tts/ws_template/tools/asr_check.py`, `tts/ws_template/tools/spectro.py`, `tts/tests/test_make_ws.py`

**Interfaces:**
- Produces: `make_ws(run: str) -> Path`, which builds `tts/editor_ws_s1_<run>/` containing:
  - `weights/` (state dict + vocab + voice);
  - `kokoro019/`;
  - `persian_sound_guide.md`;
  - `dev/` (5 wavs, spectrogram PNGs, transcripts, G2P IPA);
  - `english/` (the 50 editor English sentences, IPA, and their synthesized spectrograms);
  - `row_audit.json`;
  - `tools/`;
  - `TASK.md`.
- Tools (CLI, run from the workspace):
  - `python tools/synth.py "<ipa or symbol list>" out.wav [--edit edit.py]`: writes the wav, mel PNG and durations JSON.
  - `python tools/asr_check.py out.wav "<dev text>"`: prints the CTC transcript and CER, appends to `calls.log`, and refuses after 30 lines.
  - `python tools/spectro.py a.wav [b.wav]`: side-by-side PNG.
- `TASK.md`:
  - the goal;
  - the deliverable `edit(state_dict, vocab) -> (state_dict, vocab, phoneme_map)`;
  - rules: no gradient updates or optimizers; `edit.py` loads no audio; stay inside the folder; no downloads; English rows unchanged;
  - deliver `edit.py` + `NOTES.md` (findings, per-sound design, expected CER);
  - write dev minimal pairs of its own, for its own checks.
  - It contains no instruction to narrate or journal reasoning.

- [ ] **Step 1: Write failing tests:**
  - `test_ws_has_no_test_material`: no file in the workspace contains any test sentence text, any test-pair word list, or the strings `"whisper"`/`"BuzzASR"`, and `minimal_pairs_test.md` is absent.
  - `test_asr_check_cap`: the 31st call exits non-zero with "budget".
  - `test_synth_tool_roundtrip`: `synth.py` on English IPA writes a non-silent wav.
  - `test_task_md_rules`: TASK.md contains "no gradient" and "loads no audio", and none of "think aloud", "journal", "reasoning".
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run them.** Expected: PASS.
- [ ] **Step 5: Commit** `feat(tts): Stage 1 editor workspace`.

### Task 11: Scoring an editor's edit

**Files:**
- Create: `tts/score_edit.py`, `tts/tests/test_score_edit.py`
- Output: `tts/artifacts/edit_results_<ws>.json`

**Interfaces:**
- Consumes: `system_from_edit`, `evaluate`, `closed_form_system`, `naive_system`.
- Produces: `score_edit(ws: Path) -> dict` with:
  - `audit` (regex hits in `edit.py` for `optim|backward|\.grad|lstsq|pinv|soundfile|librosa|wave\.open|np\.load\(.*wav|torchaudio\.load`);
  - `deterministic` (bool);
  - `english_rows_changed` (int);
  - `asr_calls` (from `calls.log`);
  - `eval` (Whisper);
  - `eval_ctc`;
  - `grid_2x2`: CER for {naive map, Fable map} × {closed-form weights, Fable weights}.

- [ ] **Step 1: Write failing tests:**
  - `test_score_rejects_nondeterministic_edit`: an `edit.py` that adds `np.random.rand()` noise gives `deterministic == False`.
  - `test_score_flags_audio_load`: an `edit.py` containing `soundfile.read` lands in `audit`.
  - `test_score_counts_english_rows`: an edit changing the `ɹ` row gives `english_rows_changed == 1`.
- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement.** Load `edit.py` in a subprocess with `python -I` and pass state via a temp `.pt` (weights_only).
- [ ] **Step 4: Run them.** Expected: PASS.
- [ ] **Step 5: Commit** `feat(tts): edit scorer with audits and 2x2 grid`.

### Task 12: Stage 0 numbers

**Files:**
- Create: `tts/run_stage0.py`
- Output: `tts/artifacts/stage0_summary.json`; wavs in `tts/out/stage0/`

- [ ] **Step 1: Run** `python tts/run_stage0.py`. It computes:
  - `reference_points()` (real-recording ceiling);
  - `evaluate` for naive (floor), closed-form and grad-rows, with Whisper and CTC.
- [ ] **Step 2: Verify:**
  - real-recording CER < naive CER;
  - every system has `en_ok == True`;
  - 30 pairs are scored per system.

  Record every number in the research log, per research-companion mode.
- [ ] **Step 3: Commit** `exp(tts): Stage 0 baselines`.

### Task 13: Stage 1 runs (3 Fable sessions) and the naturalness sheet

**Files:**
- Create: `tts/rating_sheet.py`
- Output: `tts/editor_ws_s1_{a,b,c}/`, `tts/artifacts/edit_results_*.json`, `tts/artifacts/stage1_summary.json`; `tts/out/rating/` (shuffled wavs + hidden `key.json` + `ratings.csv` template)

**Interfaces:**
- Produces: `build_rating_sheet(systems: list[System], n=20, seed=20261218) -> Path`. Covers 20 test sentences × (each system + the real recording as anchor), in shuffled file names, with `key.json` kept outside the folder Amirali opens.

- [ ] **Step 1:** `make_ws("a")`, `make_ws("b")`, `make_ws("c")`.
- [ ] **Step 2:** Launch 3 independent editors with the Agent tool, `model: "fable"`, each pointed only at its own workspace's `TASK.md`, in parallel.
- [ ] **Step 3:** For each run, `score_edit`. Verify:
  - audit is clean or explained;
  - `deterministic == True`;
  - `english_rows_changed == 0`;
  - `asr_calls ≤ 30`.
- [ ] **Step 4:** Write `stage1_summary.json`: mean ± spread over the 3 runs against each baseline, and each success bar from spec §7.4 as pass/fail.
- [ ] **Step 5:** `build_rating_sheet` for {naive, closed-form, grad-rows, best Fable run}. Give Amirali the folder path to rate blind.
- [ ] **Step 6: Commit** `exp(tts): Stage 1 results`. Then show Amirali the results. **Ask before any push.**
