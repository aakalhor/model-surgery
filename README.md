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

## Repository layout

- `spike/`: the throwaway first experiments.
  - `data.py`, `data_scripts.py`: download parsing and MNIST-style preprocessing.
  - `train_base.py`: the base CNN.
  - `baselines.py`, `script_baselines.py`: baselines.
  - `evaluate_edit.py`: harness-side scoring and audit.
  - `editor_ws*/`: each editor's task, its `edit.py`, its notes and analysis scripts.
  - `artifacts/`: result JSONs and the base weights.
- `docs/superpowers/specs/`: the design for the full experiment harness.

## Data

| Dataset | Use | License |
|---|---|---|
| MNIST | base network training | CC BY-SA 3.0 |
| HODA Persian digits ([reader and files](https://github.com/amir-saniyan/HodaDatasetReader)) | Persian test and example photos | see source |
| [Devanagari Handwritten Character Dataset](https://archive.ics.uci.edu/dataset/389) (Acharya & Gyawali, 2015) | Devanagari digits | CC BY 4.0 |
| [Handwritten Chinese Numbers](https://data.ncl.ac.uk/articles/dataset/Handwritten_Chinese_Numbers/10280831/1) (Newcastle University) | Chinese numerals, writer-disjoint split | CC BY 4.0 |

Datasets are not stored in this repository.

## Related work

- Takehi et al., [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/) (MIT, Nov 2026)
- [WeightCode](https://arxiv.org/abs/2611.25476) (arXiv 2611.25476)
- [Do we need an LLM for weight-space programming?](https://arxiv.org/abs/2611.34612) (arXiv 2611.34612)
- [From diagnosis to repair](https://arxiv.org/abs/2612.14947) (arXiv 2612.14947)
- [Replication study](https://arxiv.org/abs/2611.21449) (arXiv 2611.21449)

## License

Code: MIT. Text and results: CC BY 4.0.
