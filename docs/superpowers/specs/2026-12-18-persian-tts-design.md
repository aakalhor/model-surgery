# Teaching an English text-to-speech model to speak Persian: design

Dec 18, 2026 · Amirali (with Claude)

Part of `model-surgery`. Follows the digit spikes, where Claude Fable 5.2 wrote weights by hand that taught an English-digit CNN Persian, Devanagari and Chinese digits from a description and 5 photos per digit (77.5%, 85.7% and 76.5%, with English unchanged).

## 1. Intent

Take a small, open **English-only** text-to-speech (TTS) model and have a frontier model (Claude Fable 5.2) **edit its weights** so it speaks **Persian** from Persian text. It works from a written sound and grammar guide and a **very small amount of Persian audio**.

The goal is the best result we can get. The paper reports two things:
- **Intelligibility:** can a Persian listener, human or machine, understand it?
- **Naturalness:** does it sound like Persian?

This is the speech version of the project's first two claims:
- **Rewire:** most Persian sounds exist in English and only need connecting.
- **Build:** خ, غ/ق, the glottal stop and the trilled ر do not exist in English, and must be built in weight space by reasoning.

Why it matters: low-resource languages lack the hours of studio audio that TTS training needs. A few clips plus a description would change that. Farsi comes first.

## 2. Goals, non-goals, anti-goals

**Goals**
- G1. *[Claude's call]* **3 independent Fable sessions per stage and setting**, so results have a spread, not one lucky run. A harness in which Fable inspects and edits a TTS model through a Python sandbox, with counted tool budgets and full logs, reusing the digit-spike pattern.
- G2. **Stage 1 (reasoning only):** Fable sets the vectors for Persian sounds in the model's sound (phoneme) tables, reusing English sounds and building missing ones by vector arithmetic. No training.
- G3. **Stage 2 (only where Stage 1 fails a sound):** targeted, hand-written edits in deeper layers for sounds the tables alone cannot produce.
- G4. **Stage 3 (Fable-chosen minimal training):** Fable picks a small set of weights and fits them on a few minutes of Persian audio. This is compared against ordinary fine-tuning on the same audio.
- G5. A fixed evaluation: automatic Persian ASR error rate, a minimal-pair test for the built sounds, and blind native ratings by Amirali.

**Non-goals**
- A production Persian TTS, voice cloning, or a new voice. The output keeps the base model's English voice.
- Fixing Persian text-to-phoneme conversion (G2P) in general. G2P is a fixed front-end for all arms (see §5), so its errors do not mix with the weight edits.
- Tracks C (distilling a multilingual speech model) and the voice-assistant idea: these are separate designs.

**Anti-goals** (failure even if the numbers look good)
- Any test sentence, its audio or its ASR score reaching Fable or shaping the method.
- Imitating the ManaTTS speaker's voice. The dataset asks users not to. We use its audio only as reference and as the small training budget in Stage 3. We never train a voice to sound like her, and we do not release any model fitted to sound like her.
- An "LLM edit" reported as a win when a closed-form baseline matches it.
- Results that can't be rerun: every edit is a saved program, and every session is logged with the exact model ID and guide versions.

## 3. Constraints

- **Disk:** C: has about **18 GB free**. Budget: model about 0.4 GB, ASR models up to about 4.5 GB, a ManaTTS subset of 1 GB or less, CUDA PyTorch about 3 GB. Download subsets only, and check free space before each download.
- **Compute:** RTX 3070 laptop (8 GB), driver 610. **Amirali approved installing the CUDA build of PyTorch** (about 3 GB), used for Stage 3, its baselines and faster scoring.
- **Fable cannot hear audio.** It works from spectrogram images, numeric features (mel frames, formants, pitch, durations) and a **counted ASR check tool** (see §6) on its own dev sentences.
- **How Fable runs (Amirali's decision):** as Claude Code subagents on `fable`, each in its own workspace folder, like the digit spikes. There is no API key and no extra spend. Logs record every action, its code and its output, but **not reasoning summaries** (those need the API). The harness tools (`synth`, `asr_check`) are Python scripts in the workspace, with budgets counted by a call log and audited afterwards, as in the spikes.
- **Safeguards:** prompts must not ask Fable to narrate or expose its reasoning. A request like that was flagged as `reasoning_extraction` on Dec 18, 2026. Reasoning summaries come only from the API's `display: "summarized"` thinking when the API harness is used.
- **Licenses:**
  - Kokoro-82M: Apache-2.0.
  - ManaTTS: CC0.
  - ASR models: per their cards; we use them only for scoring.
  - G2P: whichever we choose must allow research use, and it is recorded.

## 4. Approaches considered

1. **Table-only edit:** set Persian sound vectors by reasoning. Purest "no training" claim. Rhythm and intonation stay English. Sounds the deeper layers can't render may come out muffled.
2. **Table plus targeted deep edits:** higher ceiling, much harder (82M weights, chunked work).
3. **Fable-chosen minimal training:** best quality and still minimal data, and its choices are compared against brute-force fine-tuning.

**Chosen (by Amirali):** run them as stages, **1 → 3, with 2 only for sounds that still fail after 1.** Each stage is its own result.

## 5. The system

### 5.1 Base model
- **Kokoro-82M v0.19** (hexgrad, Apache-2.0), the English-only release. It is StyleTTS 2 based, with an iSTFTNet decoder. The pipeline is: phoneme tokens → PL-BERT → text encoder → prosody/duration predictor → decoder. There are **two token-input tables, PL-BERT's and the text encoder's**, and both must be edited consistently.
- If v0.19 can't be fetched, use v1.0, and treat any non-English symbols already in its vocabulary (such as /x/ trained on Spanish) as existing blocks. This must be **reported**, because it weakens the "build" claim for those sounds.
- **Existing rows for "missing" sounds** *[Claude's call]*: StyleTTS2's symbol list likely already has rows for x, ʔ, ɣ, ɢ, q, r, χ, probably barely trained. Before any editing, the harness measures every row: its distance from its initialization statistics and its use in English text. Fable and all baselines see the rows as they are. The "build" claim is reported only for sounds whose rows measure as untrained, and the table is published.
- Voice: one fixed English voicepack (chosen by the builder, recorded) for every arm.

### 5.2 Front-end (fixed for all arms)
- Persian text → phonemes with one open, Ezafe-aware G2P if one with a usable license is available (e.g. Sharif's GE2PE, or eSpeak-ng `fa` with its known weaknesses). It is chosen and frozen **before** any editing.
- Output is a Persian phoneme sequence in IPA, which the harness turns into model tokens through a **mapping table** that the editor controls (new symbols get new rows).
- Test sentences go through the same frozen G2P. Amirali spot-checks the G2P output of 20 dev sentences, and G2P errors are reported separately.

### 5.3 The Persian sound and grammar guide (the "description")
`persian_sound_guide.md`, drafted by Claude and **corrected by Amirali (native speaker) before any run**:
- the inventory of 23 consonants and 6 vowels, each with an articulatory description (place, manner, voicing, lip rounding) and its closest English sound;
- the missing sounds, described precisely: /x/ خ, /ɣ~ɢ/ غ/ق, /ʔ/ ع/ء, trilled /r/, and vowels whose quality differs (/ɒ/ آ, /æ/, /e/, /o/);
- grammar and prosody that affect speech:
  - word stress, mostly final on nouns and adjectives; verbs with prefixes differ;
  - the Ezafe link (/-e/, /-je/ after vowels) and its rhythm;
  - SOV order and falling statement / rising question intonation;
  - syllable shape (no initial clusters in native words);
  - gemination.

### 5.4 What Fable gets (per stage)
- The model code and weights in a sandbox, numpy/PyTorch read access, and a `synth(phonemes) → audio, mel, durations` tool.
- The guide (§5.3).
- **A few Persian dev clips from ManaTTS with their G2P phonemes:** 5 clips (about 30 s) in Stages 1–2, as spectrogram images and numeric features. It never gets test sentences.
- `asr_check(phonemes or text)`: synthesizes a **dev** sentence and returns the Persian ASR transcript and CER. It is **capped** (e.g. 30 calls per session) and never runs on test sentences. *[Claude's call]* It uses the **light CTC model** (wav2vec2-large-xlsr-53-persian), never the Whisper model that produces the final CER, so Fable can't tune to the final scorer. Baselines that use an ASR signal use the same CTC model.
- Its own analysis: probing which channels or units respond to frication, voicing, nasality and trills in English audio; drawing or synthesizing; comparing spectrograms.

### 5.5a What the map can express *[Claude's call]*
`phoneme_map` is code: a function from the G2P's IPA sequence (with any stress marks it gives) to a model token sequence. It may map one phoneme to several tokens (e.g. ʔ → a short closure plus a token), add stress, length and intonation tokens the model already knows, and apply context rules such as Ezafe rhythm, final stress and question rise. This is where the grammar half of the guide acts. To keep the comparison honest, results are reported as a 2×2: {naive map, Fable's map} × {baseline weights, Fable's weights}. That separates what the map adds from what the weights add.

### 5.5 What Fable writes
`edit.py: edit(state_dict, vocab) -> (state_dict, vocab, phoneme_map)`. It is pure and deterministic, and loads no audio. It can:
- set rows of both token tables for Persian symbols;
- add rows for new symbols;
- (Stage 2) change deeper weights in places it names, with a stated reason.

English behaviour must be unchanged (§7.3).

## 6. Stages

| Stage | Fable may | Audio it sees | Claim |
|---|---|---|---|
| 0. Setup | (no Fable) | — | Baselines, frozen G2P, frozen test set, ASR upper bound |
| 1. Reason | Edit token tables only; vector arithmetic; no gradients | 5 dev clips (about 30 s) | Speech can be rewired, and missing sounds built, by reasoning |
| 2. Reach deeper | Stage 1 + hand edits in named deeper layers for sounds that fail the **dev** minimal-pair check | same | Missing sound-making blocks can be built by hand |
| 3. Choose training | After its hand edit, pick which weights to fit and how, on k minutes of audio; gradients allowed as its tool | k = 1, 5, 10 minutes | Reasoned, targeted training beats brute force at equal data |

*[Claude's call]* Which sounds go to Stage 2 is decided only on **dev minimal pairs**: pairs Fable writes itself from the guide, checked with `asr_check`. Amirali's 30 test pairs are never used to choose or tune anything.

Stage 3's fine-tuning needs a loss without Kokoro's (unreleased) training pipeline. Suggested: mel L1 after DTW alignment between synthesized and real audio, through the frozen duration predictor. **The builder must check this works on English first.**

*[Claude's call, to protect the no-imitation anti-goal]* The Stage 3 objective is **speaker-invariant**: the main loss is the CTC loss of the light Persian ASR on the synthesized audio (does it say the right sounds?), plus duration targets from the ManaTTS clips' alignments. There is **no mel or timbre loss against her recordings**. Frozen for every arm, Fable's and baseline 3: the decoder, the style/voicepack, and the F0 and energy path. Trainable: token rows and, at most, the text side (PL-BERT, text encoder, duration predictor). A voice-similarity check against ManaTTS (speaker-embedding cosine) must not rise above the unedited model's, or the run is flagged.

## 7. Evaluation (fixed before any run)

### 7.1 Test material
- **Test sentences:** 100 ManaTTS sentences held out from every dev clip and every Stage 3 minute, picked once by seed, stored as an index file.
- **Minimal pairs:** 30 word pairs (`tts/minimal_pairs_test.md`), drafted by Claude and checked by Amirali that differ only in one built or tricky sound, e.g. خار/کار (x/k), غم/گم (ɣ/g), قلب/کلب (ɢ/k), سعید/سید (ʔ), ر trill vs English r, and vowel pairs (آ/ا). Each word is synthesized in a carrier sentence.

### 7.2 Metrics
- **Primary: CER** of a strong Persian ASR on the synthesized test sentences. Final numbers use a Whisper-large-v3 Persian fine-tune (e.g. BuzzASR/persian). A lighter CTC model (e.g. wav2vec2-large-xlsr-53-persian) is used for quick checks.
- **Reference points:**
  - ASR CER on ManaTTS's real recordings of the same sentences (the ceiling);
  - ASR CER on the unedited English model fed Persian phonemes through the naive map (the floor).
- **Minimal-pair accuracy:** can the ASR (and Amirali, blind) tell which word of each pair was spoken? This is the direct test of the "built" sounds.
- **Naturalness:** Amirali rates 20 test sentences per system, 1–5, blind and in random order, with the real recordings mixed in as anchors.
- **English retention:** ASR WER on 50 English sentences (an English ASR) must stay within 1 point of the unedited model, plus spot listening.

### 7.3 Baselines
1. **Naive map:** each Persian phoneme becomes its closest English symbol, and missing ones fall back to a neighbour (خ→k, ق→g, ʔ→nothing, r→English r). This is the "hand-mapped head" analog.
2. **Closed-form, no LLM:** a least-squares map from articulatory features (place, manner, voicing, rounding, height, backness) to the existing English token vectors, used to predict vectors for missing sounds. This is the "Do we need an LLM?" baseline.
3. **Equal-data, no-LLM baseline for Stage 1** *[Claude's call]*: fit only the new Persian rows by gradient, with the same CTC objective, on the same 30 s of dev clips. This is the "imprinting on the same photos" analog.
4. **Fine-tuning at equal data (Stage 3):** fit the same new rows, then the whole text side, on the same k minutes, with no Fable choices.

### 7.4 Success bars (fixed now)
- **Stage 1:**
  - clearly lower CER than the naive map;
  - lower CER than the closed-form baseline;
  - CER at least matching the equal-data gradient baseline (3), as Devanagari matched imprinting;
  - minimal-pair accuracy above chance for every built sound;
  - English retention held.
- **Stage 3:** at equal minutes, Fable's chosen fit beats plain fine-tuning on CER or naturalness, without losing English.
- A clean failure is still reported, as a finding about where reasoning stops.

## 8. Outputs
- Audio samples per system for the same sentences, with the CER, minimal-pair and naturalness tables.
- Every session log, every `edit.py`, and the guide versions.
- A page in the style of the digit report, so a reader can see what Fable did step by step.
- Repository: committed to `model-surgery`. **Every push needs Amirali's OK.**

## 9. Left to the builder
- How to fetch v0.19 and its exact vocabulary and tensor names. Inference code: the official `kokoro` package or a minimal reimplementation.
- The choice of G2P among the open options, after a license check.
- ASR model loading, batching, and CPU vs GPU.
- The ManaTTS subset download method (streaming or parquet shards) within the disk budget.
- Sandbox tool APIs and budgets (synth calls, ASR checks, wall time).
- The Stage 3 loss details, after the English sanity check.
