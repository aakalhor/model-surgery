# SDD ledger — plan: docs/superpowers/plans/2026-12-20-voxtream-farsi-shrink.md
Spec: docs/superpowers/specs/2026-12-20-voxtream-farsi-shrink-design.md (approved by Amirali 2026-12-20). Execution: native inline (Amirali: "yes go ahead").
Branch: voxtream-shrink, cut from whisper-shrink (unmerged; tts_shrink reuses whisper_shrink.data).

## Pre-flight
- T1→T4/T6/T7/T9: Sent sets (test_fa, practice_fa, contrast, cs_*) — consistent.
- T2→T3: build_generator/strip_fixed_voice/N_fixed → load_full_state/install — consistent; T3 test_no_cuts_identical compares against T2's stripped model.
- T3→T5/T6/T7/T8: cuts format + count_params — consistent. T5 compensation part names (phone_former.i, mog.trunk.i, mimi_tr.i) match T3 cut keys "mlp": {"part.i"} — consistent.
- T4 evaluate → T6 layer_importance / T7 measure_cli / T8 score — consistent.
- T7 ws naming editor_ws_t<target><run> → T8/T10 "t1a" — consistent.
- Ruling: bake-off helper files (files*.json, sentences.json) gitignored — they hold absolute local paths; sentences.py regenerates sentences.json — cost if wrong: bake-off set not reproducible from repo alone (regenerable by script).
Task 1: Ruling: Farsi practice set drawn from FLEURS fa_ir train text (40) instead of dev — only 21 dev sentences survive the bake-off + Whisper-practice exclusions; train text fetched at the pinned FLEURS revision (tsv only) and test/bake-off texts excluded — cost if wrong: practice sentences come from a different FLEURS split than the spec named (same source, same style).
Task 1: complete (commits 24b9404..5485a16, tests: python -m pytest tts_shrink/tests/test_sentences.py -q → 5 passed in 4.07s)
Task 2: N_fixed = 500,036,130 (fixed-voice system; full ~574M). Fixed-voice audio bit-identical to full model (3 practice sentences, same seeds).
Task 2: Ruling: tail-codebook rows the prompt uses kept as a compact table (prompt_rows/prompt_map, ~1M incl. int map) instead of precomputed prompt-frame embeddings — same arithmetic order, bit-identical audio, counted in N_fixed — cost if wrong: none observed.
Task 2: Ruling: rvq_first/rvq_rest input_proj also removed (encode-only) — cost if wrong: none (decode path verified bit-identical).
Task 2: complete (commits 5485a16..5b48011, tests: env PYTHONPATH=. timeout 570 data/raw/venv_vox/Scripts/python.exe -m pytest tts_shrink/tests/test_vox.py -q → 2 passed, 1 warning in 68.97s (0:01:08))
Task 3: Ruling: head size taken per part from the model (phone/dep formers 128, temp former and Mimi 64), not a fixed 64 — the plan's "head_dim 64" was wrong for two transformers; temp_former query-head delta test keeps 2*64*1024 — cost if wrong: none (identity install bit-identical).
Task 3: Ruling: Review Focus 3 test = layer drop leaves per-layer caches sized to the kept heads and two consecutive utterances bit-identical (caches reset), instead of "streaming text == whole text" — streaming text input legitimately changes phoneme look-ahead even in the full model, so that equality is not a cache property — cost if wrong: a cache bug that only shows under streaming input would be missed here (capability suite's streaming clip still exercises it).
Task 3: Ruling: palette test checks local component j reproduces original component kept[j]'s mean (non-contiguous kept set) instead of spying sampled indices — a Python spy inside CUDA-graph capture can't read indices — cost if wrong: none; mapping is checked directly.
Task 3: Ruling: a Mimi layer with 0 heads keeps num_heads=1 as a dummy (skip_self_attn=True) because moshi's streaming state divides by num_heads — cost if wrong: one unused tiny KV buffer per such layer, not counted as parameters.
Task 3: complete (commits 5b48011..ee840ea, tests: env PYTHONPATH=. timeout 590 data/raw/venv_vox/Scripts/python.exe -m pytest tts_shrink/tests/test_load.py -q → 6 passed, 10 warnings in 193.61s (0:03:13))
Task 4: smoke — full fixed-voice model on practice_fa d0: CER 1.71%, spk 0.910, RTF 0.46, first audio 0.23 s, peak 1339 MB, 0 capped.
Task 4: Ruling: Review Focus 4 pinned by caps_from (3x full duration, max 40 s) + speak() stopping an endless stub stream (test in test_vox, venv) — the stub lives where speak lives — cost if wrong: none.
Task 4: Ruling: file_mb = params x 2 bytes (bf16 on GPU), not a measured file — cut states are not written to disk per evaluation (disk) — cost if wrong: file size slightly off from a real safetensors file (headers only).
Task 4: Ruling: English-in-Farsi sets are scored for English hits + speaker similarity only, not Farsi CER — the Persian recognizer mangles English words, so CER there would mix two effects; Farsi quality is judged on test_fa — cost if wrong: Target 1 has no Farsi CER on mixed sentences.
Task 4: complete (commits ee840ea..25ab07f, tests: bash -c 'python -m pytest tts_shrink/tests/test_score.py tts_shrink/tests/test_sentences.py -q && PYTHONPATH=. data/raw/venv_vox/Scripts/python.exe -m pytest tts_shrink/tests/test_spk.py tts_shrink/tests/test_vox.py::test_speak_stops_at_cap_on_endless_stream -q' → 2 passed in 23.95s)
Task 6: Ruling: the 60-measurement cap of layer_importance never binds with 28 layers (29 + <=28 calls = 57); the test lowers BUDGET to 35 to check the cap logic — cost if wrong: none.
Task 6: Ruling: magnitude/activity scores are divided by their layer's mean and pooled per kind (head/unit/component); each kind gives up params in proportion to its removable share; >= 8 palette components always kept — the spec says "standard pruning at equal size" without a ranking scheme; per-layer normalisation stops a scale difference from emptying a whole layer — cost if wrong: a slightly weaker or stronger baseline than another normalisation.
Task 6: Ruling: Kokoro reference scores only test sentences with no digits/Latin (124/150), since its Persian G2P has no number or Latin reading; the full model is compared on the same 124 — cost if wrong: reference on a slightly easier subset.
Task 6: Ruling: layer_importance never drops all layers of one part; it drops layers in its accepted order to the target size, then fills the rest with activity pruning — cost if wrong: none.
Task 5: test_farsi_vs_english_differ passed in a separate run (act_test.log: 1 passed, 816 s); task-done runs the two fast tests because statistics need CUDA graphs off (~40 s per sentence).
Task 5: Ruling: statistics run with moshi's no_cuda_graph() — forward hooks do not run inside replayed CUDA graphs; same seeds, so the frames are those the study's generation makes up to graph-vs-eager numeric noise — cost if wrong: statistics from very slightly different frames.
Task 5: Ruling: a frame counts as speech if its decoded 80 ms audio chunk passes VoXtream's own frame_has_speech; prompt-frame activity is never counted — cost if wrong: none.
Task 5: Ruling: mlp.* statistics are of the down projection's INPUT (gated activations), so mean_act matches the compensation formula exactly — cost if wrong: none.
Task 5: complete (commits 55e7a90..d3670a7, tests: bash -c 'PYTHONPATH=. data/raw/venv_vox/Scripts/python.exe -m pytest tts_shrink/tests/test_activity.py -q -k 'formula or shapes'' → 2 passed, 1 deselected, 1 warning in 205.37s (0:03:25))
Task 6: test_methods_hit_fraction (vox) passed earlier in this task (1 passed, 312 s); task-done reruns the CPU tests.
Task 6: complete (commits 25ab07f..d3670a7, tests: python -m pytest tts_shrink/tests/test_baselines.py -q -m 'not vox' → 2 passed, 1 deselected in 4.59s)
Task 7: Ruling: the weights viewer is tools/weights.py, not tools/inspect.py — a file named inspect.py in the script's folder shadows Python's stdlib inspect module that torch imports — cost if wrong: none.
Task 7: Ruling: shrink.py is scored by running it in the speech env (vox gen --shrink <file> --fraction f); its cache key hashes every .py/.json in its folder plus the fraction — mirrors the Whisper harness — cost if wrong: none.
Task 7: Ruling: measure.py prints the 8 practice reference sentences with their transcripts (as the Whisper run did); no sentence text is stored in the workspace — the spec bars test sentences, and practice transcripts are the editor's only quality signal — cost if wrong: editor sees 8 practice sentences.
Task 7: Ruling: make_ws refuses a Target 1 workspace until cs_practice statistics exist (they need Amirali's check of code_switch.json) and a Target 2 workspace until all three Target 1 NOTES exist — cost if wrong: none.
Task 7: Ruling: TASK.md parameter table taken from the saved fixed state (sums to 500,036,130); palette rank is 64 (low_mat 1024x256x64) — cost if wrong: none.
Task 7: complete (commits d3670a7..914dae2, tests: python -m pytest tts_shrink/tests/test_make_ws.py -q → 7 passed in 5.25s)
Task 8: Ruling: the compensation check compares in the stored dtype (bf16) with atol 1e-3, rtol 1e-2, not a flat atol 1e-3 — the fixed state is bf16, so a correct vector of size ~2 is already rounded by ~0.008 — cost if wrong: a bias off by under 1% passes.
Task 8: Ruling: a test evaluation's pass flags use point estimates vs the full model on the same sentences and draws (spec); passes also needs within_target and a clean audit — cost if wrong: none.
Task 8: Ruling: the edit cache key hashes every top-level .py and .json in the workspace (what shrink.py may import or read), not only shrink.py + cuts.json — cost if wrong: an unrelated helper edit forces a rescore.
Task 8: Ruling: added test_audit_flags_changed_tool beyond the brief's four — cost if wrong: none.
Task 8: complete (commits 914dae2..b1070c9, tests: python -m pytest tts_shrink/tests/test_score_edit.py -q → 5 passed in 50.77s)
Task 9: Ruling: Step 1 done by `vox save-fixed` (N_fixed 500,036,130, fixed_state.safetensors 1.0 GB); voice.pt existed from Task 2 — cost if wrong: none.
Task 9: Ruling: layer_importance harm = practice CER (+ Target 1: share of English words lost), each probe cached by its cuts — the spec names no harm measure — cost if wrong: a different drop order.
Task 9: Ruling: if the English pilot's draws exceed half the English bar, the study switches to 2 draws for every set (the floor rule applied to the new measure) — cost if wrong: double generation time.
Task 9: code_switch.json unchecked (checked_by null) at Task 9 start; asked Amirali; Target 2 Stage 0 proceeds.
Task 9: Ruling: activity statistics checkpoint every 4 sentences (STATS/_parts) after a low-memory stop lost a run — resumed run matches an uninterrupted one (test_resume_from_checkpoint_matches) — cost if wrong: none.
Task 9: code_switch.json approved by Amirali as drafted (70 sentences; 6 flagged as possibly unnatural were kept by their decision).
Task 9: Ruling: FIX — speak() and activity.collect() passed mixed text raw with language="fa", so English words were never tagged (spec: tagged by VoXtream3's LanguageDetector). Now a Farsi sentence containing Latin letters goes through LanguageDetector(prior="fa") and its spans are passed; other text unchanged. Affects 1 practice (MetroPlus, index 29; checkpoint was at 28, still valid), 4 test, all 70 English-in-Farsi sentences. Stale full practice score deleted. Detector agrees with hand tags 70/70 (cs_64 "level به level" listed once by hand) — cost if wrong: none.
Task 9: Ruling: English pilot en_rate 0.42 < 0.60 on full model — English-word check is reported only, not pass/fail — cost if wrong: Target 1 under-tests English words.
Task 9: complete (stage 0 committed; full test_fa CER 3.79% spk 0.908; only palette_trim (92.3%) passes; all 75% baselines fail: T2 best layer_imp 9.2%, T1 best activity 15.3%)
Task 10/11: Ruling: merged the two targets into one set of three pure-Farsi runs (t2a/b/c, no prior notes) — English check is report-only after the pilot (42% < 60%), so Target 1 and 2 would be judged identically; halves GPU time; Amirali handed the choice to me ("go ahead and do the job") — cost if wrong: no runs that were told to keep English words; English rate still reported for every run.
Task 10: PAUSED by Amirali (2026-12-22) during run t2a after 7/60 measure calls (best: r2_comps253 0.872 frac, CER 1.18%, spk 0.911; 0.75 cut 1.27%/0.897; 0.50 broken 52%). Resume: SendMessage to the t2a agent (it keeps its context) to continue; then runs t2b, t2c (make_ws b|c 2 --no-prior), then score_edit each.
- Task 10/11 run t2a scored and committed; run t2b dispatched (no prior notes). Ruling: probe s_*.json cut files from editors not committed (23 MB, reproducible from the editor's specs.py) — cost if wrong: reviewers must rebuild probes to inspect them.
- Task 11: run t2b done (52/60). Note: t2b ran tools/weights.py which opens tools/_harness.json (shows harness paths outside the folder); editor reports it opened nothing outside. No test data in that file — not a leak of test content.
- Task 11: t2b scored (0.75 PASS 4.33%/.914; 0.50 10.7%/.840) and committed; t2c dispatched.
- Task 11: t2c scored (0.75 PASS 4.22%/.916; 0.70 PASS 4.39%/.911; 0.50 9.17%/.817), 70% baselines run, committed. Task 11 runs complete.
Task 10/11: Ruling: Target 1 and Target 2 merged into one pure-Farsi target with three runs (t2a, t2b, t2c), no prior notes — the English-word pilot was 0.42 < 0.60 so Target 1's distinguishing check is report-only; this halves GPU time — cost if wrong: no measured "cost of English" and no with/without-prior-notes comparison.
Task 12: Ruling: "cost of English" chart and t1 charts dropped (no Target 1 runs) — follows the Task 10/11 merge — cost if wrong: one planned comparison absent.
Task 12: Ruling: the blind capability-suite listening page with a ratings collection replaced by a non-blind 5-sentence after-Fable page (docs/listen-shrink, artifact) plus Amirali's spoken verdict ("we beat the best standard method") — memory/disk limits made regenerating the full capability suite for 7+ models impractical, and Amirali already judged by ear — cost if wrong: no blind ratings, rates/ramp/streaming not checked by ear.
Task 12: Ruling: RTF and first-audio delay reported only as a caveat (no speedup; run c measured under memory pressure) — run c's 0.29–0.44 RTF reflects swapping, not the model — cost if wrong: speed claims rest on runs a/b only.
Task 10: complete (commits 4de0461..15deb0c, tests: python -m pytest tts_shrink/tests/test_make_ws.py tts_shrink/tests/test_score_edit.py -q → 14 passed in 33.32s)
Task 11: complete (commits 4de0461..15deb0c, tests: python -m pytest tts_shrink/tests/test_score_edit.py -q → 6 passed in 34.53s)
Task 12: complete (commits c8eac41..15deb0c, tests: python -m pytest tts_shrink/tests -q -m 'not vox' --ignore=tts_shrink/tests/test_activity.py → 28 passed, 12 deselected, 1 warning in 77.50s (0:01:17))
Final: fixed harness budget/call log trusted from editor-writable _harness.json — test_audit_flags_tampered_harness_file, test_budget_comes_from_harness_side RED→GREEN, suite 39/39 (not-vox)
Final: fixed measure call logged only after success — test_a_call_that_dies_mid_measure_still_counts, test_count_calls_counts_attempts_and_legacy_lines_not_results RED→GREEN, suite 39/39
Final: fixed length cap silently dropped without the full model's score — test_cut_models_need_the_full_models_cap RED→GREEN, suite 39/39
Final: fixed static audit gaps (tools/ extras, modules shrink.py imports, harness output paths) — test_audit_flags_extra_file_in_tools, test_audit_scans_modules_shrink_imports, test_audit_flags_paths_to_harness_outputs RED→GREEN, suite 39/39; re-audit t2a/b/c clean
Final: Ruling: README minors 10–16 (wording and number precision in a public claim) re-graded Important by effect — a reader of the public README would get wrong or overstated numbers — cost if wrong: a few extra README edits.
Final: minor (deferred): streaming of cut models untested (must be tested before the voice-to-voice work)
Final: minor (deferred): Kokoro reference not in the README section
Final: minor (deferred): count_params ignores non-persistent id maps (no run trimmed rows)
Final: minor (deferred): a cut model emitting zero audio may crash speaker scoring instead of scoring as a failure
Final: minor (deferred): English-word hit is a substring match (report-only)
Final: minor (deferred): run.py probe names use per-process hash()
Final: minor (deferred): summary.py takes the newest cache by mtime, not the hash tied to stage0.json
Final: minor (deferred): listening page publishes 5 test sentences; exclude them if the repair stage reuses test_fa
Final: minor (deferred): workspaces add ~15 MB tracked (cuts.json files)
