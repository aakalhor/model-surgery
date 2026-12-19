# Track A + shared harness: design

Dec 17, 2026 · Amirali (with Claude)

Parent plan: `Weight-space capability grafting plan.md` (project root). This document covers the **shared editing harness** and **Track A (Persian digits, zero examples)**. Tracks B and C get their own design documents later; they reuse this harness.

## 1. Intent

Show that a frontier LLM, working only from a text description, can add a new 10-class Persian-digit head to a small CNN trained only on English digits (MNIST), with **zero Persian images** seen by the LLM or used in the method, and beat prototype-imprinting and few-shot fine-tuning baselines. Released as an open-source repo and paper under Amirali's name, for low-resource communities, Farsi first.

Second goal, added in this design: **study what context the frontier model needs to program weights.** The user's view is that the prompt and the context package (weight slices, Network Dissection, Grad-CAM, Feature Visualization) strongly affect results, and that the model may invent useful analyses of its own. Both are measured, not just tuned.

## 2. Goals, non-goals, anti-goals

**Goals**
- G1. A reusable harness where a frontier model edits a PyTorch network through a Python sandbox and a toolbox of interpretability tools, under counted budgets, with every session logged in full.
- G2. A proxy development task (see §5) for tuning prompts and context packages without touching Persian data.
- G3. A context-package study: which tools help the editor, and what does it choose when free.
- G4. The Track A headline: "the zero-example edit was worth N real images", at three access levels, against all baselines, with MNIST accuracy within 0.5 points.

**Non-goals**
- Tracks B and C (separate designs).
- Training-from-scratch tricks that beat our baselines by tuning the base CNN. The base CNN is ordinary.
- A general-purpose sandbox product.

**Anti-goals** (failure even if numbers look good)
- Any Persian image, HODA statistic or HODA-derived score reaching the editor or the method design, other than the 8 score-only check() calls at access level 3. In particular: **prompts and packages are never tuned against HODA.**
- An "LLM" result that a closed-form baseline matches or beats, reported as a win.
- Results that cannot be rerun: every edit must be a saved program, every session a saved log with the exact prompt, package version and model ID.
- Silent use of gradients for weight updates.

## 3. Constraints

- Hardware: Windows 11, RTX 3070 laptop (8 GB). Installed PyTorch is CPU-only today; CPU is enough for Track A. CUDA build is optional now, needed for B/C.
- Python 3.10, numpy 1.26, anthropic SDK 0.111 already installed.
- Budget: WeightCode sessions cost ~US$5–13 each. Iterate on a cheaper Claude model; spend frontier calls on final runs. The user sets an API spending cap.
- **Gradient rule (reworded from the parent plan):** *no gradient updates to weights* in Track A. Gradients used for reading the network (Grad-CAM, feature visualization) are allowed and declared in the paper.
- HODA is test data only. It lives outside the sandbox's reach; check() is computed harness-side.

## 4. Approaches considered

1. **Fixed package, one shot.** Precompute all analyses, one prompt, model returns a weight program. Cheapest and cleanest for comparing packages, but the model cannot explore or invent analyses.
2. **Agent with a toolbox (chosen).** Multi-turn tool-use loop. The model works in a Python sandbox, calls interpretability tools on demand within counted budgets, and may write its own analyses. Study arms are implemented as toolbox restrictions; a "fixed package" arm is the same harness with tool outputs preloaded in the first message, so approach 1 is a special case. Costs more per run and varies more, so needs repeats. Matches WeightCode's setup, keeping comparisons fair.
3. **Plan, then edit.** One call writes analysis code, the harness runs it, a second call edits. Cheaper and more predictable, but cannot follow up on surprises.

The user picked **2**.

## 5. Tasks

### 5.1 Proxy dev task (for tuning; no Persian data)
- Base: CNN trained on MNIST digits **0–4 only**.
- Editor's job: add digits **5–9** as a **separate 5-way head** (mirroring the separate Persian head in §5.2, so tuning practises the same operation), from English text descriptions of their strokes, with zero images of 5–9 visible to the editor (the sandbox's MNIST copy contains only 0–4). *[Claude's call]*
- The 5–9 descriptions are written by Claude **after** Amirali's `persian_digits.md` exists, copying its format and level of detail, so tuned prompts carry over. *[Claude's call]*
- Scored on MNIST test 5–9; retention scored on MNIST test 0–4.
- All prompt and package tuning happens here. After tuning, the prompt and package are **frozen with a version tag** before any Persian run.
- Known weakness, to state in the paper: 5–9 share a script and style with 0–4, so this task is easier than Persian. It's for tuning, not for claims.

### 5.2 Persian task (for claims)
- Base: CNN trained on full MNIST 0–9, 3 seeds.
- Editor adds a **separate 10-way Persian head** (a second output head; the English head is untouched except where the editor deliberately frees idle units, subject to the retention rule).
- Input: `persian_digits.md`, written by Amirali, describing each digit's strokes **in the forms HODA uses** (۴, ۵, ۶ have regional variants).
- Scored on the HODA test split, **Persian head alone** (the input is known to be Persian; joint English+Persian routing is out of scope and stated as a limitation). Retention: MNIST test accuracy within 0.5 points of the unedited model. *[Claude's call]*
- `persian_digits.md` is written from Amirali's general knowledge of the script, **without looking at HODA**. Where a digit has common variants (۴, ۵, ۶), all common variants are described. This keeps HODA out of the method design. *[Claude's call]*

### 5.3 Foreign networks (generalization)
- 1–2 pretrained MNIST CNNs downloaded from Kaggle / Hugging Face, chosen for a permissive license. Run the frozen method on them as a robustness check ("works on networks we didn't build").
- Load only through safe paths (safetensors, or `torch.load(weights_only=True)`); record source URL, license and hash.

## 6. The harness

### 6.1 Loop
A Python orchestrator runs a tool-use conversation with the Claude API. Each turn the model may call tools; the harness executes them, enforces budgets, returns results (text, arrays as text summaries, images as image blocks) and logs everything. The session ends when the model calls `submit(program_path)` or a budget runs out. The submitted program is re-run from scratch on a clean copy of the base weights to produce the final edited network.

### 6.1a What a weight program is *[Claude's call]*
A Python file defining `edit(weights: dict[str, np.ndarray], arch: dict) -> (weights, arch)`. `arch` is a small JSON-able spec the harness turns back into a PyTorch model. Allowed: add a new head reading the penultimate features; add new units/channels to existing layers (with matching zero-initialized fan-in/fan-out elsewhere); re-purpose idle units. Not allowed in Track A: new layers or skip connections (kept for Track B). Programs are pure numpy and deterministic, so they can be re-run on other seeds and foreign networks.

### 6.2 Tools (the toolbox)
| Tool | Returns | Gradients? |
|---|---|---|
| `describe_network()` | architecture, layer shapes, parameter counts | no |
| `read_weights(layer, slice)` | a weight slice as text, with stats | no |
| `weight_stats(layer)` | per-unit norms, sparsity, dead/idle units on base data | no |
| `run_python(code)` | stdout/stderr and saved files from the sandbox; numpy access to weights | no (see 6.4) |
| `forward(images)` | activations / logits on MNIST-in-sandbox or editor-drawn images; **counted** | no |
| `dissect(layer)` | Network Dissection on a **synthetic stroke-primitive probe set** (bars at angles, arcs, loops, hooks, dots, V/Λ shapes, at several positions/scales): top concepts per unit with IoU | no |
| `feature_viz(layer, units)` | activation-maximizing images per unit, returned as images | yes, read-only |
| `grad_cam(images, class)` | heatmaps, returned as images | yes, read-only |
| `check(program_path)` | **score only** on held-out HODA check split; access level 3 only; capped at 8 | n/a |
| `submit(program_path)` | ends session | n/a |

The stroke-primitive probe set is the bridge between dissection labels and the Persian descriptions ("unit 14 = right-leaning diagonal" ↔ "۷ is a V"). It is generated synthetically, never from HODA.

### 6.3 Access levels (from parent plan)
1. Weights only: no `forward`, no MNIST images in sandbox, no `dissect` / `feature_viz` / `grad_cam` (they need forward passes).
2. Level 1 + `forward` and the read-only analysis tools, on MNIST or editor-drawn images.
3. Level 2 + 8 `check()` calls.

### 6.4 Rules and enforcement
- Every tool call, prompt, response, image and program is logged to `results/sessions/<run_id>/`.
- Budgets (forward-pass count, check calls, total tokens, wall time) are enforced harness-side.
- Retention rule: if the submitted program drops MNIST (or 0–4) accuracy by >0.5 points, the run is marked failed-retention (still reported).
- **Loophole, stated openly:** the editor could hand-write a forward pass or backprop in numpy inside `run_python`, bypassing levels and the gradient rule. Mitigations: (a) the prompt forbids it; (b) torch is not importable in the sandbox; (c) at level 1 no images are present; (d) every session log is audited (automated scan + manual read) and violations are reported, not hidden.
- Isolation: the sandbox runs as a subprocess with its own working directory; HODA files live outside it and are read only by the harness's `check()`. (Windows offers no strong sandbox; this is honesty-level isolation, acceptable for a research harness whose logs are public.)

### 6.5 Models
- Iterate on a cheaper Claude model; final runs on the most capable Claude model available at run time. Exact model IDs are confirmed against the Claude API docs when building, and recorded per run.
- Prompt caching for the static parts (system prompt, network description) to cut cost.

## 7. Context-package study (proxy task, access level 2)

Cumulative arms, each a toolbox restriction:
- **P0** raw weights only (`describe_network`, `read_weights`, `run_python`, `forward`)
- **P1** P0 + `weight_stats`
- **P2** P1 + `dissect`
- **P3** P2 + `feature_viz`
- **P4** P3 + `grad_cam`
- **Open** everything, and the prompt explicitly invites the model to write its own analyses
- **Preloaded** P4 outputs put in the first message, no further tool calls (approach-1 baseline)

Size: 7 arms × 3 base seeds × 2 repeats = 42 sessions on the cheaper model.

**Picking the frozen package (fixed now):** highest mean new-class accuracy on 5–9 among arms whose runs pass the retention rule in ≥5 of 6 runs; ties within 1 point go to the cheaper arm. *[Claude's call]* Report success rate, new-class accuracy, retention, cost, and **which tools the Open arm chose and what it wrote** (qualitative finding).

## 8. Baselines (Persian task)

- Random head; hand-mapped head (۱ copies the 1 unit, etc.). The ۰–۹ → 0–9 mapping is set by Amirali from script knowledge before any run, choosing the most visually similar English digit for each, and saved in the repo. *[Claude's call]*
- Closed-form least squares on editor-drawn synthetic images (no LLM reasoning), and the same on harness-drawn renders of the descriptions
- Prototype imprinting and head fine-tuning with 1, 5, 10, 50 real HODA images (from a HODA train split disjoint from the test and check splits)

## 9. Final runs and outputs

- Persian: 3 access levels × 3 seeds × 2 arms (frozen best package; Open) = 18 frontier sessions. At US$5–13 each, roughly US$90–235, plus proxy-study cost.
- One session per seed is the main result. Secondary result: each session's program re-run unchanged on the other two seeds and on the foreign networks (§5.3), testing whether programs are reusable. *[Claude's call]*
- Outputs: results table; plot of Persian accuracy vs number of real HODA images fine-tuning needs to match; MNIST retention; context-package study table; foreign-network table; full session logs; NOTES.md.
- **Success bar (fixed now, from parent plan):** beat random and hand-mapped heads clearly, keep MNIST within 0.5 points, match fine-tuning with ≥5 real images. ≥10 is a strong result.

## 10. Data handling

- MNIST via torchvision.
- HODA: download from the official source; split into train (baselines only), check (level-3 check() only) and test (final scoring only), fixed by seed and saved as index files.
- **Preprocessing parity:** HODA images are converted to MNIST format (28×28, digit fit in 20×20 box, centered by center of mass, same polarity and normalization). This is decided and frozen *before* any editor run, using only HODA's format, not its scores. Sanity check: a CNN trained on HODA-train with this preprocessing should reach normal accuracy on HODA-test.

## 11. Left to the builder

- Base CNN architecture details within 50k–200k params, 2–3 conv layers + linear head; training recipe.
- Exact probe-set generator, Network Dissection IoU threshold, feature-viz regularization.
- Repo layout (parent plan: models, data, harness, experiments, results, notes), test strategy, logging format.
- Exact budgets per level (forward-pass count, token cap, wall time).
- Which foreign MNIST networks to download (permissive license required).
- Prompt wording; the first draft is versioned as `prompts/v0` and tuned only on the proxy task.
