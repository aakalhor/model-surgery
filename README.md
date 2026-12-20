# model-surgery

**Weight-space capability grafting.**

**Started December 17, 2026 · Amirali**

Can a frontier language model read a trained neural network's weights and **write new weights by hand** that give it a new skill, with no training loop and little or no data?

This repository records that question and the first experiments, in public and dated, as the work happens.

## The idea

Today, teaching a network a new skill takes thousands of labeled examples, GPUs, and a risk of forgetting old skills. That blocks anything small or niche: a low-resource language, a rare condition, one studio's style. But most new skills are new combinations of building blocks a network already has (strokes, curves, textures). A frontier model is fast at spotting patterns in numbers and at linear algebra, so it may be able to do that wiring directly.

Three claims, in order of ambition:

1. **Rewire.** Add a skill by connecting blocks the network already has.
2. **Build.** Add a missing block when the skill needs one.
3. **Distill.** Carve a small single-purpose specialist out of a large general model (long-term goal: a small speech model that speaks one language, such as Farsi, as well as a large multilingual one).

The goal is open-source work with impact for low-resource communities, Farsi first.

## First results (spikes, December 18, 2026)

A small CNN (108,618 weights) is trained only on English handwritten digits (MNIST, 98.8%). It is then shown digits from another script, which it fails on. A Claude model works in a sandbox: it reads the weights, runs forward passes, looks at a text description and (in some runs) **5 real photos per digit**, and writes a Python program that sets new weights. **No gradient descent, regression, least squares or any fitting is allowed**, and copying average activations into weights (prototype imprinting) is forbidden because that is the baseline. English accuracy must not drop.

### Persian digits (HODA test set, 20,000 digits)

| Method | Persian | English | Nonzero weights written |
|---|---|---|---|
| Original English network | 27.3% | 98.8% | — |
| Claude Opus 5.5, text description only | 57.3% | 98.8% | 1,399 |
| Least squares on synthetic drawings of the text (no data, no LLM reasoning) | 65.6–68.7% | 98.8% | 1,290 |
| **Claude Fable 5.2, text + 5 photos per digit** | **77.5%** | **98.8%** | **353** |
| Prototype imprinting, same 50 photos | 82.1% | 98.8% | 1,280 |
| Head fine-tuning, same 50 photos | 84.9% | 98.8% | 1,290 |
| Head trained on all 60,000 Persian training images | 96.7% | 98.8% | 1,290 |

What we learned:

- With 5 photos per digit, Fable 5.2 **rewired existing units** by hand (it added only one new unit) and reached 77.5%. That is close to, but still below, prototype imprinting on the same photos: the same pattern WeightCode reported on CIFAR-100.
- Its own prediction before scoring was 80% (range 72–88%), and it named the weakest digit correctly.
- From the photos alone it found two digits that the text description had wrong.
- With text only, setting weights by hand (57.3%) lost to a plain least-squares fit on the model's own drawings (65.6–68.7%). The model's value there was in drawing the digits, not in hand-setting weights.
- The English network's features already separate Persian digits almost perfectly (96.7% with a trained head), so this task tests rewiring, not building missing blocks.

### Devanagari and Chinese numerals

The same English network and the same rules, now with Claude Fable 5.2 given a short text description and 5 photos per digit. The Chinese test set uses only writers whose handwriting the editor never saw.

| Script | English network as-is | **Fable 5.2, 5 photos per digit** | Imprinting, same photos | Fine-tuning, same photos | Head trained on all data |
|---|---|---|---|---|---|
| Persian (HODA, 20,000) | 27.3% | **77.5%** | 82.1% | 84.9% | 96.7% |
| Devanagari (UCI DHCD, 3,000) | 24.6% | **85.7%** | 85.1% | 86.6% | 98.6% |
| Chinese numerals (Newcastle, 8,000) | 13.0% | **76.5%** | 80.1% | 84.2% | 95.2% |

English accuracy stayed at 98.8% in every run, and no existing weight was changed.

- **Devanagari:** the hand-written head matched prototype imprinting, which is within the test set's noise. Fable reused the English head where digits look alike: १ looks like an English 9, so १'s score starts from English 9's score. It also built one new "cup" unit for ५.
- **Chinese:** Fable reported that no existing fc1 unit was cleanly selective for any numeral. It used none of them and instead built 33 new units from the network's stroke-orientation detectors: bar counts per row, side walls, legs, a hook, and AND units made as `min(a, b) = a − ReLU(a − b)`. A trained head reaches 95% on the existing fc1 units, so the information is there, but spread across units that don't each mean one thing. **Linearly separable is not the same as hand-readable,** and when the features aren't readable, the editor goes down a layer and builds its own.

### Caveats

These are single runs on one network seed: spikes to learn what works, not final numbers.

- The Persian descriptions were written before any scoring, but later runs were set up after per-digit Persian test results had been seen.
- The editor runs were Claude subagents in a local folder, isolated by instruction and checked by audit, not by an OS sandbox.
- Least-squares regularization strength was picked after seeing test scores, so the top of its range is optimistic.

## An English voice learns Persian (December 19, 2026)

[Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) v0.19 is a small text-to-speech model trained only on English. Claude Fable 5.2 read its weights, listened through tools (spectrograms, a limited number of speech-recognizer calls on its own practice sentences) to 31 seconds of Persian audio, and wrote `edit.py` by hand: **6 new token rows**, each a hand-written mix of existing English rows, plus pronunciation rules (final-syllable stress, doubled t/d so they aren't flapped into ر, coda h). **No training of any kind**; the scorer audits every `edit.py` for gradients, fitting and audio loading.

Character error rate of a Persian speech recognizer on 100 held-out test sentences (lower is better):

| System | Error rate |
|---|---|
| Real human recordings | 4.6% |
| **Fable, best run (b)** | **10.6%** |
| Fable run a | 13.6% |
| Fable run c | 16.0% |
| Naive map (nearest English sound) | 16.4% |
| Rows from a feature formula / rows trained on the same 31 s | 16.7% / 16.7% |
| Unedited model reading Persian sounds | 23.1% |

What it found on its own, in all three runs:

- **The two token tables do different jobs.** One sets a sound's colour, the other its timing and energy (whether a closure is made), so each new sound got a separate recipe for each table. Example: خ = colour 0.6·h + 0.4·k with the timing of ʃ, so the air never stops.
- **A trill needs at least two tokens**: the decoder only makes amplitude dips at token boundaries.
- **English habits break Persian**: flapped t/d is heard as ر, and unstressed vowels get swallowed. Light stress on every vowel and doubled t/d fix most of it.

Limits, stated plainly:

- Runs a and b are significantly better than every baseline (paired bootstrap, 95%); run c is not.
- The sounds English never had are still weak: ق/غ is told apart from گ only at chance, and خ beats chance on one recognizer but not the stricter one. That is the target of the next stage.
- Run b left English untouched. Runs a and c changed the `?` and `!` rows, so English questions and exclamations got slightly longer (word recognition unchanged).
- Three runs, one voice, one recognizer family; naturalness ratings by a native speaker are still to come.

Code: `tts/`. Design: `docs/superpowers/specs/2026-12-18-persian-tts-design.md`. Every decision taken during the build is in `docs/superpowers/plans/2026-12-18-persian-tts-stage0-1.ledger.md`.

## Repository layout

- `spike/`: the throwaway first experiments.
  - `data.py`, `data_scripts.py`: download parsing and MNIST-style preprocessing.
  - `train_base.py`: the base CNN.
  - `baselines.py`, `script_baselines.py`: baselines.
  - `evaluate_edit.py`: harness-side scoring and audit.
  - `editor_ws*/`: each editor's task, its `edit.py`, its notes and analysis scripts.
  - `artifacts/`: result JSONs and the base weights.
- `tts/`: the speech experiment: model loading, Persian text-to-sound, baselines, scorer, each Fable run's workspace (`editor_ws_s1_*`), and its tests (`python -m pytest tts/tests`).
- `docs/superpowers/specs/`, `docs/superpowers/plans/`: the designs, build plans and decision ledgers.

## Data

| Dataset | Use | License |
|---|---|---|
| MNIST | base network training | CC BY-SA 3.0 |
| HODA Persian digits ([reader and files](https://github.com/amir-saniyan/HodaDatasetReader)) | Persian test and example photos | see source |
| [Devanagari Handwritten Character Dataset](https://archive.ics.uci.edu/dataset/389) (Acharya & Gyawali, 2015) | Devanagari digits | CC BY 4.0 |
| [Handwritten Chinese Numbers](https://data.ncl.ac.uk/articles/dataset/Handwritten_Chinese_Numbers/10280831/1) (Newcastle University) | Chinese numerals, writer-disjoint split | CC BY 4.0 |

| [ManaTTS](https://huggingface.co/datasets/MahtaFetrat/Mana-TTS) | Persian speech: 31 s for the editor, 100 test sentences | CC0 |

Datasets are not stored in this repository.

## Related work

- Takehi et al., [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/) (MIT, Nov 2026)
- [WeightCode](https://arxiv.org/abs/2611.25476) (arXiv 2611.25476)
- [Do we need an LLM for weight-space programming?](https://arxiv.org/abs/2611.34612) (arXiv 2611.34612)
- [From diagnosis to repair](https://arxiv.org/abs/2612.14947) (arXiv 2612.14947)
- [Replication study](https://arxiv.org/abs/2611.21449) (arXiv 2611.21449)

## License

Code: MIT. Text and results: CC BY 4.0.
