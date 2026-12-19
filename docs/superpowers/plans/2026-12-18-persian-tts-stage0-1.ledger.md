# SDD ledger — plan: docs/superpowers/plans/2026-12-18-persian-tts-stage0-1.md
Spec: docs/superpowers/specs/2026-12-18-persian-tts-design.md
Setup: Ruling: worked on branch tts-stage0-1 in the main checkout, not a separate worktree — data/ and spike artifacts are gitignored and live only here; nothing is pushed without Amirali's OK — cost if wrong: main checkout is on a feature branch while we work.
Pre-flight:
- T2→T3/T7/T8/T10/T11: Base, synth, tokens_from_ipa, UnknownSymbolError, build_from_state — consistent.
- T3→T4: PERSIAN_PHONEMES, split_ipa — g2p output must be ⊆ PERSIAN_PHONEMES∪{ˈ," "}; consistent.
- T3→T8: row_audit english_count used for naive map — consistent.
- T4→T5: g2p used for length cap; T5 split_items(ipa) → T7 — consistent.
- T6→T5 test: test_ctc_real_dev_ceiling needs dev clips (T5) — order OK (T5 before T6).
- T2 Step5 English listen check needs EnglishASR (T6). Ruling: T2's ASR check deferred to T6's test_english_asr_on_kokoro (already in plan) — cost: none.
- T7→T11: system_from_edit, evaluate — consistent. T8→T9: closed_form_system start point — consistent.
Task 1: Ruling: installed torch 2.12.0+cu130 (no 2.12 build in cu128 index; driver 610 supports CUDA 13) — keeps torch major.minor 2.12 — cost if wrong: none seen; spike rescored 77.465% unchanged.
Task 1: complete (commits 5926403..7f3c502, tests: python -m pytest tts/tests/test_env.py -q → 1 passed in 8.66s)
Task 2: Ruling: editable state is a flat dict[str, np.ndarray] ("<part>.<param>") via Base.model_state(), not torch state_dict — Fable works in numpy as in the digit spikes — cost if wrong: one conversion layer.
Task 2: Ruling: table rows = n_rows(vocab) = max id + 1 (178), not len(vocab) (177): v0.19 symbol list repeats the apostrophe so id 174 is unused; new symbols get id n_rows(vocab) — cost if wrong: none, asserted in test.
Task 2: Ruling: tokens_from_ipa expands a multi-char symbol (e.g. tʃ) into its chars when each char is in vocab (v0.19's own spelling); unknown-symbol test uses Ж since ʡ is in vocab — cost if wrong: a G2P typo made of valid chars would not raise.
Task 2: Ruling: synth seeds torch (0) before every call because the iSTFTNet source adds random noise — deterministic output verified on GPU.
Task 2: complete (commits 7f3c502..7c44c99, tests: python -m pytest tts/tests/test_kokoro_io.py -q -p no:warnings → 6 passed in 29.35s)
Task 3: complete (commits 7c44c99..70478ee, tests: python -m pytest tts/tests/test_inventory.py tts/tests/test_row_audit.py -q -p no:warnings → 8 passed in 22.69s)
Task 3: Ruling: .gitignore 'data/' anchored to '/data/' so tts/data/harvard.txt can be committed; first task-done recorded an empty range, corrected — cost: none.
Task 4: Ruling: G2P = Homo-GE2PE (MIT, HF rev 9587f1e7, safetensors; PER 3.98% on SentenceBench), the improved successor of the plan's GE2PE — Ezafe-aware, verified — cost if wrong: none vs plan intent.
Task 4: Ruling: Parsivar normalizer not used (ships .pkl pickles); our normalize_fa replaces it — cost: small input-normalization differences from the authors' pipeline.
Task 4: Ruling: g2p output also keeps punctuation tokens . , ? ! (spec 5.5a needs question rise); test_g2p_inventory allows PUNCT — cost: phoneme maps must handle these tokens (Kokoro vocab has them).
Task 4: Ruling: the "20 fixed dev sentences" are 20 Claude-written Persian sentences in g2p_fa.FIXED_SENTENCES (ManaTTS splits come in Task 5) — they are not ManaTTS test text — cost: none.
Task 4: complete (commits 70478ee..485980e, tests: python -m pytest tts/tests/test_g2p_fa.py -q -p no:warnings → 8 passed in 30.97s)
Task 5: Ruling: one ManaTTS shard (part 67, picked by rng(20261218)) instead of "fewest shards" search — one shard (1.75 h, 1500 clips) covers all splits — cost if wrong: all splits come from a few audiobooks of one speaker (same as dataset anyway).
Task 5: Ruling: only rows with transcript match quality HIGH are eligible — test references must be reliable — cost: none.
Task 5: Ruling: dev clips drawn from 5-8 s (inside the brief's 4-9 s) so 5 clips always total 25-40 s; texts disjoint across splits too — cost: none.
Task 5: Incident: first build was reaped for low system RAM (other apps hold ~15 GB); extraction now streams 16-row batches and G2P runs lazily. Recorded, no data affected.
Task 5: complete (commits 485980e..5fcda55, tests: python -m pytest tts/tests/test_data_mana.py -q -p no:warnings → 7 passed in 0.47s)
Task 6: Ruling: Whisper fine-tune decoded with special-token ids from its added_tokens.json (transformers 5.8 misreads them) and a start-token-only prompt — chosen on the 5 DEV clips (CER 0.085 vs 0.184/0.292), never on test — cost if wrong: final-scorer CER is higher than it could be, equally for every system.
Task 6: Ruling: added test_whisper_real_dev_ceiling (2 dev clips, CER < 0.25) and release_models() between tests — machine RAM is tight (segfault with 3 models resident) — cost: none.
Task 6: Note: cer_fa does not convert digits to words; Whisper may write numbers as digits — affects all systems equally; recorded in asr_models.json.
Task 6: complete (commits 5fcda55..9671355, tests: python -m pytest tts/tests/test_asr.py -q -p no:warnings → 9 passed in 40.84s)
Task 7: Ruling: carrier IPA is "kælæmeje ___ ɾɒ begu." (tap ɾ for را, no stress mark, final period) instead of the plan's "kælæmeje ˈ___ rɒ begu" — matches the frozen G2P's conventions so pair words differ from test sentences only in the word — cost if wrong: none for the contrast.
Task 7: Ruling: cer_test = mean of per-sentence CER; pairs_acc = mean over 60 trials (each word of each pair as the spoken word) — cost: corpus-level CER would weight long sentences more.
Task 7: Ruling: evaluate() takes injectable persian_asr/english_asr and a limit (for fast tests) and caches the unedited model's English WER in artifacts/en_wer_base.json — cost: none.
Task 7: Ruling: build_from_state now builds a fresh architecture (_new_model) and loads state, instead of deepcopy — weight_norm non-leaf tensors can't be deep-copied; English audio identical (test_build_from_state_grows) — cost: none.
Task 7: complete (commits 9671355..e3cd507, tests: python -m pytest tts/tests/test_eval.py tts/tests/test_system.py tts/tests/test_kokoro_io.py -q -p no:warnings → 14 passed in 28.11s)
Task 8: Ruling (fixes Task 3): row audit now counts en-us AND en-gb phonemizations (v0.19 has British voices) — ɒ is trained (505); untrained Persian targets = x, ɢ, r (+ ASCII g, which is the same sound as used ɡ) — cost if wrong: none; the earlier en-us-only audit overstated the build set (ɒ).
Task 8: Ruling: naive fallback uses IPA ɡ (U+0261) for ɢ and ASCII g, not the plan's ASCII "g" — v0.19's ASCII g row is untrained — cost: none.
Task 8: Ruling: closed-form predicts only x, ɢ, r (Persian sounds with no English-used row); ASCII g maps to the used ɡ; features use 9 places, 7 manners, 12 other tags (plan said 8/6) to cover dental θ/ð, tap and trill — cost: none.
Task 8: Ruling: closed-form overwrites the existing untrained rows for x, ɢ, r (they exist in v0.19's vocab) rather than appending rows — cost: none.
Task 8: Finding: closed-form LOO cosine on English rows = 0.124 (lambda 10): articulatory features explain v0.19's token rows weakly.
Task 8: complete (commits e3cd507..8ce791e, tests: python -m pytest tts/tests/test_baselines.py tts/tests/test_row_audit.py -q -p no:warnings → 11 passed in 23.37s)
Task 9: Ruling: 24k->16k resampling done in torch (windowed-sinc FIR, up 2/down 3) and cuDNN disabled during training forward (cuDNN RNN backward needs train mode; we keep eval mode, dropout off) — cost: slower training.
Task 9: Ruling: non-target rows are restored from a saved copy after every optimizer step (bit-identical guarantee, test_only_new_rows_change) — cost: none.
Task 9: Finding: Persian CTC loss on dev 2.2433 -> 2.2421 after 50 steps (x/ɢ rare in 31 s, trill r absent); English sanity 1.729 -> 1.621.
Task 9: complete (commits 8ce791e..f9325de, tests: python -m pytest tts/tests/test_grad_rows.py -q -p no:warnings → 3 passed in 467.40s (0:07:47))
Task 10: Ruling: English examples = IPA for all 50 editor sentences + pre-synthesized wav/spectrogram for the first 10 (the synth tool makes more) — cost: none.
Task 10: Ruling: asr_check counts budget from a log OUTSIDE the workspace (tts/out/asr_calls/<run>.jsonl) and refuses exact test sentences by SHA-256 (no test text in the workspace); Fable's own pair words are not blocked but every checked text is logged for audit — cost: a Fable dev pair could coincide with a test pair word; detectable in the log.
Task 10: Ruling: Stage 1 rule "only token-table rows English doesn't use may change, new rows allowed" stated in TASK.md (spec Stage 1 = token tables only) — cost: none.
Task 10: Caveat: test-pair word بعد (pair 15, ʔ/none) appears as an example in the frozen, approved guide — reported, guide not edited.
Task 10: Process note: tests were written before the code but not run RED in between (code written in the same batch); all 5 passed on first run.
Task 10: complete (commits f9325de..cc205ef, tests: python -m pytest tts/tests/test_make_ws.py -q -p no:warnings → 5 passed in 39.63s)
Task 11: Ruling: edit.py is loaded in-process from its file path (importlib, no sys.path change) instead of a python -I subprocess — the phoneme_map is a Python callable the evaluator must call, which cannot cross a process boundary; sibling-module shadowing is impossible without a sys.path entry — cost if wrong: edit.py code runs in the scorer process (it is written by our own subagent and audited first).
Task 11: Ruling: determinism = SHA-256 over (state, vocab, map outputs on all Persian symbols + dev IPA) across two runs; added other_params_changed and new_rows fields; the editor-map x closed-form-weights grid cell is "n/a" when the map uses rows that model lacks — cost: none.
Task 11: complete (commits cc205ef..2d22b6f, tests: python -m pytest tts/tests/test_score_edit.py -q -p no:warnings → 3 passed in 19.95s)
Task 12: Ruling: minimal pairs are scored by FORCED CHOICE (recognizer log-likelihood of carrier+true word vs carrier+other word; CTC = -CTC loss, Whisper = teacher-forced log-prob with the model's own special-token prefix), replacing transcript-CER comparison — on the naive system, transcripts of carriers had 0.2-0.6 CER and often matched neither word, so the CER rule measured carrier noise, not the contrast; decided before any Fable run, applied to every system alike — cost if wrong: forced choice is more lenient than open transcription (it only asks "which of two"), so pair accuracy reads higher than a human open-response test would.
Task 12: Ruling: automatic pair accuracy uses 29 pairs / 58 trials — pair 20 (کُرّه/کَره, the only trill/tap pair) is spelled identically once diacritics are stripped, so text recognizers always tie; the trill is judged only in Amirali's listening test; the frozen pairs file is not edited — cost if wrong: no automatic number for the trill at all.
Task 13: Ruling: the 3 Fable sessions run one after another, not in parallel (plan Step 2 says parallel) — 0.7 GB RAM free on this machine; three concurrent Kokoro/recognizer processes risk a killed tool call mid-session; independence is kept by separate fresh workspaces and fresh agents — cost: ~3x wall-clock time.
Task 12: Ruling: gradient baseline made reproducible — CTC loss on CPU, torch deterministic algorithms (warn_only: the vocoder's reflection-pad backward has no deterministic CUDA kernel), CUBLAS_WORKSPACE_CONFIG in tts/__init__; at lr 1e-3 two runs and a checkpoint-resumed run are bit-identical (tests), at lr 1e-2 runs diverge after step 1 — cost: slower steps (~7 s).
Task 12: Ruling: grad_rows lr = 1e-3, not the plan's 1e-2 — chosen on DEV training loss only (sweep, 40 steps: 3e-4 2.319->2.377, 1e-3 2.319->2.342; 1e-2 not reproducible and flat 2.243->2.242 at 50 steps in Task 9); 300 steps run in resumable 50-step chunks after a memory-pressure kill — cost if wrong: baseline 3 under-tuned; finding: row-only gradient on 31 s barely moves the loss (rare sounds, few frames, rounded durations).
Task 12: complete (commits 2d22b6f..3dec032, tests: python -m pytest tts/tests/test_eval.py tts/tests/test_baselines.py -q -p no:warnings → 14 passed in 26.17s)
Task 12: Ruling: tts/artifacts/grad_rows_rows.npz (9.5 KB, the trained x/ɢ/r rows) is committed despite the *.npz ignore — reproducibility of baseline 3 — cost: none.
Task 13: Ruling: score_edit caches each evaluation part (whisper, ctc, 3 grid cells) and resumes — a full scoring run takes >10 min and was killed under memory pressure in the background — cost: none.
Task 13: Finding (from Fable run b, verified): the row audit's "untrained" flag (english_count==0 on Harvard) is wrong for x and r — their PL-BERT rows have trained-size norms (x 1.06, r 1.13; used-row median 1.03, unused median 0.23); only ɢ (0.20) is untrained. text_encoder norms do not separate used/unused. Build claim now applies to ɢ only.
Task 13: Ruling: added a 4th baseline "as_is" (model's own rows for x, r, ɢ, e, o, ɒ; no edit) — the naive map ignored trained x/r rows, so a reader could ask whether the model already speaks Persian with its own rows; result 23.1% Whisper / 29.8% CTC, same as the others — cost: none.
Task 13: Ruling: run c gets the same row_audit.json as a and b (x/r still marked english_count 0) — the three sessions must see identical inputs; the corrected norms are reported in results, not fed mid-experiment — cost: c may also miss that x/r are trained.
Task 13: Ruling: added a blind trill sheet (pair 20 کُرّه/کَره in the carrier, naive + 3 Fable runs, 8 clips) under tts/out/rating/listen/trill with key_trill.json outside — the trill has no automatic score; built inline, output only — cost: none.
Task 13: Ruling: Stage 1 workspaces committed with only editor-written files (edit.py, NOTES.md, scripts, calls.log); template copies, dev audio, renders ignored; a local path in run b's ev.sh replaced with '.' — cost: none.
Task 13: complete (commits 3dec032..eaa1859, tests: python -m pytest tts/tests/test_rating_sheet.py tts/tests/test_score_edit.py -q -p no:warnings → 5 passed in 34.65s)
Final review: fresh reviewer (Fable 5.2), verdict "With fixes": 1 Critical, 8 Important, 13 Minor.
Final: fixed C1 punctuation rows unprotected (runs a, c overwrote ? and !) — test_score_counts_punctuation_rows, test_score_english_audio_identical_for_clean_edit RED→GREEN; TASK.md corrected for future runs. Re-audit: a 2 rows, c 2 rows, b 0; English WER on ?/! sentences unchanged (13.1%), but those sentences 0.03-0.2 s longer.
Final: fixed I7 cache keyed by workspace only — test_score_cache_invalidated_when_edit_changes RED (verified against old code)→GREEN.
Final: fixed I2 closed-form rows at ~1/4 trained norm — test_closed_form_rows_at_trained_scale RED→GREEN.
Final: fixed I3 naive kept ʔ against spec §7.3 — test_naive_drops_glottal_stop RED→GREEN; naive CER 22.7% → 16.4%. Added rule_map baseline — test_rule_map_vowels_and_final_stress RED→GREEN (17.8%).
Final: Ruling: baselines 2 and 3 now use the naive map plus their own rows (test_closed_form_map_is_naive_plus_own_rows RED→GREEN) — otherwise they were handicapped by the old ʔ handling relative to naive — cost: none.
Final: fixed I1 gradient baseline kept last rows — test_keep_best_returns_lowest_loss_rows RED→GREEN; retrained from the new start: best step 172, dev loss 1.802 → 1.760; CER 16.7%. Plan's 1e-2 test replaced by the shipped config.
Final: fixed I4 degenerate 2x2 grid — test_map_only_part_uses_unedited_weights RED (after tightening a vacuous first version)→GREEN; map-only CER a 12.8 (full 13.6), b 16.0 (full 10.6), c 17.4 (full 16.0).
Final: fixed I5 pair bar — test_pair_stats_binomial, test_paired_bootstrap_ci RED→GREEN; pooled 3-run binomial on both recognizers incl. ʔ, trill listed as listening-only; CER bars now paired-bootstrap 95% CI per run vs every baseline.
Final: fixed I6 workspace not tamper-evident — test_tools_intact_detects_tampering, test_asr_calls_read_from_harness_log_not_workspace, test_asr_check_refuses_test_sentence_with_punctuation RED→GREEN; runs a/b/c verified byte-identical to their template at cc205ef.
Final: fixed I8 no fetch code — test_ensure_free_runs_before_every_download RED→GREEN. Ruling: tts/fetch_data.py is not run against the network (would re-download ~7 GB on a 20 GB-free disk); the ManaTTS in-repo path "dataset/dataset_part_067.parquet" and short revision prefixes are unverified — cost if wrong: the script needs a path/revision fix on first real use.
Final: suite 87/87 (76 + 11 in two runs).
Final: Ruling: the listening sheet was rebuilt with the corrected baselines (0 rows had been rated) — cost: none.
Final: minor (deferred): stage0 checks key pairs_60_trials (now regenerated as pairs_scored).
Final: minor (deferred): minimal_pairs_test.md uses trill r in rows 1,3,7,11,12,13,16 while G2P/carrier use ɾ; row 18 uses ŋ outside the promised inventory; header still says "Draft v0".
Final: minor (deferred): g2p_fa digit/Latin filter misses en dash and "(" (pool split only); NBSP/\r/bidi marks, ۀ and ة not normalized.
Final: minor (deferred): rating_sheet.py calls phoneme_map without the _tokens range check.
Final: minor (deferred): make_ws deletes an existing workspace without a guard.
Final: minor (deferred): Whisper scoring prefix can include an immediate end-of-text token (silent audio).
Final: minor (deferred): test_make_ws checks pair words only in table-row format.
Final: minor (deferred): score_edit audit regex misses open(, os, importlib, non-numpy imports; no finite-value check; determinism checked in one process only.
Final: minor (deferred): cached en_wer_base has no model/version key; score_edit out_dir is cwd-relative.
Final: minor (deferred): the 400-token cap counts IPA items, not model tokens.
