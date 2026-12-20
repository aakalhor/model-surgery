# SDD ledger — plan: docs/superpowers/plans/2026-12-20-whisper-farsi-shrink.md
Spec: docs/superpowers/specs/2026-12-20-whisper-farsi-shrink-design.md (approved by Amirali 2026-12-20).
Pre-flight:
- T2→T3/T4: Item/load_audio → transcribe(audios) — consistent.
- T3→T4/T6/T8: load_full/apply_cuts/load_shrunk/count_params; cuts schema — consistent.
- T5→T6/T7/T8: collect() keys incl ffn.mean_act; compensation(stats, layer_key, removed) used by audit — consistent.
- T4→T6 layer_importance uses score_set on practice — consistent.
- T7 measure_cli (harness) consumes apply_cuts + score_set — consistent.
Task 1: Ruling: fetch ran without `python -I` — with -I the repo isn't on sys.path so `-m whisper_shrink...` can't import; fetch only writes downloaded files and extracts tars with our own traversal-checked code (data never imported) — cost if wrong: none practical.
Task 1: Ruling: contrast-language clips are fetched in Task 2, after the seeded 30-clip selection exists (needs the tsv first); fa_ir dev (369) and test (871) fetched in full, counts match tsv — cost: none.
Task 1: Ruling: no run.py yet; `run fetch` step is added with run.py in Task 9 — cost: none.
Task 1: complete (commits c80103f..18baa05, tests: python -m pytest whisper_shrink/tests/test_fetch.py -q → 3 passed in 0.23s)
Task 2: Ruling: Item gains a 'sent' field (FLEURS sentence id) so practice can exclude sentences that appear in test — spec requires no test leakage; cost: none.
Task 2: complete (commits 18baa05..d7c7046, tests: python -m pytest whisper_shrink/tests/test_data.py -q → 4 passed in 0.20s)
Task 3: Ruling: layout stores kept ORIGINAL unit indices per layer ("ffn": [unit...]) not a count — cuts are in original indices and must compose; cost: larger config (~2 MB), none else.
Task 3: Ruling: greedy decode core (prompt_ids, features, greedy_ids, ids_to_text) lives in decode.py from Task 3 because the loader tests need it; Task 4 adds batching/scoring — cost: none.
Task 3: Ruling: bias_add keys use original layer names ("{part}.{i}.fc2", "{part}.{i}.self.out", "decoder.{i}.cross.out") so they survive layer renumbering; applied after head/ffn cuts and before layer drops — cost: none.
Task 3: Ruling: zero-head attention = ZeroAttn returning out_proj.bias and pushing empty 0-head K/V into the self-attn cache (keeps cache length + causal mask right); zero-unit FFN uses 0-width Linear layers (output = fc2.bias) — cost: none.
Task 3: complete (commits d7c7046..09caba3, tests: python -m pytest whisper_shrink/tests/test_load.py -q → 5 passed, 1 warning in 25.50s)
Task 4: Ruling: our greedy loop equals HF generate(language=fa, greedy) on 3 practice clips after normalization — no suppress-token divergence seen; kept our loop (works with cut vocabularies) — cost: none.
Task 4: Ruling: a cut vocabulary without <|endoftext|> decodes to MAX_NEW (225) tokens instead of erroring (Review Focus 4) — cost: none.
Task 4: complete (commits 09caba3..177adc0, tests: python -m pytest whisper_shrink/tests/test_eval.py -q → 4 passed in 41.17s)
Task 5: Ruling: ffn.mean_act averages over ALL encoder positions (incl. padded frames, which the model really computes) because that is what a removed unit contributes on average; mean_abs/fire_rate use real-audio frames only — cost: compensation slightly off on short clips if wrong.
Task 5: Ruling: decoder stats teacher-force the full model's own greedy transcript (no references needed, so contrast languages work too) — cost: none.
Task 5: complete (commits 177adc0..1d73f3d, tests: python -m pytest whisper_shrink/tests/test_activity.py -q → 3 passed in 126.92s (0:02:06))
Task 6: Ruling: cuts_for takes optional state=/cfg= (magnitude needs weights; avoids reloading 3 GB per call) — cost: none.
Task 6: Ruling: layer_importance drops least-harmful layers only while the count stays >= target, then tops up with `activity` inside the remaining layers, so it lands on the target (+<0.01%) instead of undershooting by up to a layer (~1.7%) — cost: none.
Task 6: Ruling: head/unit split in proportion to each type's TOTAL parameter share; heads pooled across encoder-self/decoder-self/cross — as plan wrote; cost: none.
Task 6: Ruling: external models use their OWN tokenizer and feature extractor (medium/small/base have 80 mels and shifted special-token ids) through the same greedy loop; ShrunkWhisper gains model_dir — cost: none. external test was written alongside its code; mutation check (drop model_dir) made it fail (80 vs 128 mel channels), then restored.
Task 6: Ruling: tests share one session-scoped model (conftest) — full suite segfaulted (access violation in safetensors load_full) on the 5th 3 GB load with ~2 GB RAM free; cost: none.
Task 6: complete (commits 1d73f3d..4ff8681, tests: python -m pytest whisper_shrink/tests -q -p no:randomly → 26 passed, 2 warnings in 219.00s (0:03:39))
Task 7: Ruling: measure.py takes `<cuts.json>` or `shrink.py <fraction>`; the harness imports the editor's shrink.py in its own process — editor code already runs on this machine; cost: none.
Task 7: Ruling: only ONE listed compensation formula (ffn_mean on fa_practice stats) — attention-output and layer-drop compensation are not offered; cost: editor may get less from heads/layers than it could.
Task 7: Ruling: model.safetensors is a hard link set read-only (shares the file with data/; never written) — cost: none. make_ws refuses to overwrite an existing workspace (remove_ws exists for deliberate rebuilds).
Task 7: Ruling: TASK.md gives the full model's practice CER (6.6%) and tells the editor to predict practice AND test CER per fraction — cost: none.
Task 7: Ruling: tests were written before make_ws/measure_cli but first RUN after; mutation checks (budget >= -> >, a practice reference appended to TASK.md) each made the matching test fail, then restored — cost: none.
Task 7: complete (commits 4ff8681..9f1063a, tests: python -m pytest whisper_shrink/tests/test_make_ws.py -q -p no:randomly → 6 passed in 14.11s)
Task 8: Ruling: compensation is audited on shrink's OUTPUT (every fc2 bias must equal the original or original + ffn_mean of that layer's removed units; atol 2e-3 for fp16), not by parsing cuts.json — format-independent; cost: none.
Task 8: Ruling: other changed tensors (rescaling, hand-set values) are allowed by the spec, so they are LISTED (modified_tensors) rather than failing; fitting patterns are regex-scanned in every editor .py file, not only shrink.py — cost: a hand-coded fitted constant could pass if computed outside Python files in the ws.
Task 8: Ruling: the regex list from the plan applies to shrink.py; analysis scripts get only the fitting subset (they may load stats with np.load) — cost: none.
Task 8: complete (commits 9f1063a..b4e21c1, tests: python -m pytest whisper_shrink/tests -q -p no:randomly → 36 passed, 2 warnings in 227.17s (0:03:47))
Task 9: Ruling: Stage 0 runs as repeated foreground chunks (timeout 570 s) — the background run was reaped for low system RAM after 3 min; every step resumes from cached 64-clip chunks / per-layer results — cost: none.
Task 9: Ruling: found during layer_importance — config's num_hidden_layers (alias of encoder_layers) overrode the cut encoder count; fixed with test_dropped_encoder_layers_build RED->GREEN; earlier Stage 0 entries dropped no layers, so unaffected — cost: none.
Task 9: Ruling: Common Voice folder absent (data/whisper_shrink/cv_fa) — optional step skipped; README will say so — cost: no second test domain.
Task 9: Ruling: external revisions pinned at run time: medium abdf7c39, small 973afd24, base e37978b9, large-v3-turbo 41f01f3f (full shas in stage0.json) — cost: none.
Task 9: complete (commits b4e21c1..13b8e99, tests: python -m pytest whisper_shrink/tests -q -p no:randomly → 43 passed, 2 warnings in 231.29s (0:03:51))
Task 10: Ruling: end-to-end smoke test in a throwaway workspace found (1) tools/inspect.py shadowed stdlib `inspect` (broke numpy/torch imports from tools/) — renamed tools/weights.py; (2) measure_cli crashed printing Persian on the cp1252 console after logging the call — stdout reconfigured to UTF-8. Tests test_no_tool_shadows_stdlib, test_measure_prints_persian_on_cp1252_console RED->GREEN; workspace a rebuilt from the fixed template before any editor saw it — cost: none.
Task 10: Ruling: scoring run a stalled — run_shrink held both determinism-check outputs on the GPU beside the full model (~7.6 GB), spilling into shared system memory; now hashes and drops run 1 first. test_run_shrink_keeps_one_output_at_a_time RED->GREEN, score_edit tests 5/5 — cost: none.
Task 10: Ruling: scoring was still ~10x slow — audit_outputs' reference slice stayed in PyTorch's reserved cache (6.56 GB reserved), so decoding spilled to shared memory (19.9 s vs 2.2 s per batch); score() now frees the cache after the audit. test_score_frees_gpu_cache_between_audit_and_decoding RED->GREEN, score_edit tests 6/6 — cost: none.
Task 10: Ruling: resuming score_edit crashed reading its own cache with the cp1252 default — now UTF-8; test_score_resumes_from_cache_with_persian_text RED->GREEN, score_edit tests 7/7 — cost: none.
Task 10: Ruling: audit flagged run a's shrink.py for 'solve(' — it was Path(__file__).resolve(); FORBIDDEN now matches only a bare solve( or linalg.solve. test_audit_allows_path_resolve_but_flags_solve RED->GREEN, 8/8 — cost: a solver imported under an alias (e.g. 'from x import solve as s') would slip past the regex; the output audit still catches any changed tensor.
Task 10: Ruling: editor folders were 243 MB — committed deliverables, scripts, notes and logs only; intermediate cut files (exp/*.json, runs/*.json), weight-derived .npz and tools/_harness.json (local paths) are gitignored; the local username in 86 editor logs (a Python warning path) was replaced by <home> — cost: the intermediate cut files aren't public, but every one is reproducible from the committed scripts and logs.
Task 10: complete (commits b0af802..fdb22b8, tests: python -m pytest whisper_shrink/tests/test_summary.py whisper_shrink/tests/test_score_edit.py -q -p no:randomly → 13 passed in 104.39s (0:01:44))
Final review: fresh reviewer (Fable 5.2) on 5384197..fdb22b8 — "With fixes"; no rule violation found, all numbers verified.
Final: fixed C1 (baselines lacked the editors' vocabulary cut + ffn_mean) — new activity_comp baseline; test_activity_comp_gets_the_editors_free_tools RED->GREEN; run at 6 fractions (7.44 / 74.86 / 100 / 100 / 100 / 100 %); README rewritten around it. Suite 61/61.
Final: fixed I1 (audit trusted workspace stats) — audit uses harness activity.collect; test_audit_uses_harness_stats_not_workspace_copy RED->GREEN, suite 61/61.
Final: fixed I2/I3 (README overclaims: "as accurate"/"no loss"; "beat medium" for all runs) — wording now "within the 1-point bar", +0.55 CI, two of three runs vs medium with CIs; summary gains ci_vs_external; test_ci_against_external_models RED->GREEN, suite 61/61.
Final: fixed I4 (scripts not scanned for harness/audio access) — HARNESS regex over every editor .py/.sh; test_scripts_touching_harness_or_audio_fail[3] RED->GREEN, suite 61/61.
Final: fixed I5 (static scan holes; passes ignored audit; config unchecked; TASK.md wrong) — read_text/read_bytes forbidden in shrink.py except cuts.json, config equality in audit_outputs, passes/headline require audit_ok, modified_tensors carried to summary, TASK.md corrected; test_shrink_reading_another_file_fails, test_changed_config_fails_audit, test_failed_audit_never_passes_and_is_carried RED->GREEN; cached fractions re-audited without rescoring (test_cached_fraction_is_reaudited_without_rescoring RED->GREEN); runs a/b/c re-audited: all ok. Suite 61/61.
Final: fixed I6 (padding under-disclosed) — TASK.md and README now state it plainly and that its effect is untested (doc-only; no test).
Final: fixed I7 (measure cache key missed cuts.json/modules) — measure_tag hashes cuts.json and workspace modules; test_measure_tag_covers_cuts_json_and_workspace_modules RED->GREEN, suite 61/61.
Final: Ruling: I4 also suggested keeping the call-log path out of the workspace — not done; the three runs are finished and the static scan now flags harness access — cost: a future editor could still truncate the log by hand; the README states isolation was by instruction plus audit.
Final: Ruling: I5 suggested failing on any non-fc2 modified tensor — kept as listed-and-explained (spec: hand-set values allowed if explained in NOTES.md), but now carried into summary.json; all three runs have zero — cost: none for these runs.
Final: Ruling: C1 compensated variant built only for activity pruning, not layer-importance (its layer drops have no ffn_mean analogue) — cost: a compensated layer-importance top-up might do somewhat better than 100% at 0.5–0.66.
Final: Ruling: reviewer's "Declined to judge" — editor exp/runs logs unverified (static scan covers committed scripts; budget and hashes verified from call logs); README qualitative NOTES findings are attributed to runs, not independently verified; OS-level sandboxing absent and disclosed; chart was rendered and inspected by me; greedy decoding without suppress-tokens is applied equally to all systems; Common Voice absent and disclosed; cross-machine determinism not claimed; tts/ helpers used as given — cost: none beyond what the README states.
Final: minor (deferred): sec_per_clip wrong when chunks resume from cache; speed/bytes/peak GPU not in summary for baselines.
Final: minor (deferred): external model revisions resolved at run time, recorded in stage0.json but not pinned in code.
Final: minor (deferred): fetch.py docstring says run with python -I, which Ruling 9 says can't work.
Final: minor (deferred): hard-link + chmod makes the source model.safetensors read-only; remove_ws re-enables writes for all sharers.
Final: minor (deferred): apply_cuts doesn't validate duplicate indices or a vocabulary missing prompt tokens (raw KeyError).
Final: minor (deferred): measure budget check/append not atomic; crashed calls not counted.
Final: minor (deferred): README "60–61%" row compares run c at 60.8% with baselines at 60.0%; spec's mean-CER-per-size not in README.
Final: minor (deferred): run.py `full --set cv` is a stub.
Final: minor (deferred): Focus-1 test checks output length only, not cached==uncached with ZeroAttn; HF-generate equivalence covers 3 clips.
Final: minor (deferred): transformers version not pinned; _resize_attn relies on 5.8.1's reshape behaviour.
