# Task: make an English text-to-speech model speak Persian, by editing its weights

You are working on a small, open **English** text-to-speech model, Kokoro-82M v0.19 (StyleTTS 2 based,
about 82M weights). It reads a sequence of phoneme tokens and produces 24 kHz speech. It was trained
on English only. Your job: **edit its weights so it speaks Persian** from Persian phoneme sequences.
You will not train it. You design the edit by analysis.

Everything you need is in this folder. **Work only inside this folder.**

## What the model does

`kokoro019/` holds the model code. Pipeline: phoneme tokens → PL-BERT (ALBERT) → text encoder and
prosody/duration predictor → iSTFTNet decoder → audio. Each token id has a row in **two token tables**:

- `bert.embeddings.word_embeddings.weight` (178 × 128)
- `text_encoder.embedding.weight` (178 × 512)

`weights/` holds the weights as a flat dict of numpy arrays (`state.npz`, keys `"<part>.<param>"`), the
vocabulary (`vocab.json`, symbol → id; one symbol per character, so English "tʃ" is the two tokens t, ʃ)
and the fixed English voice. `row_audit.json` shows, for every token row, how often English text uses
it (`english_count`, counted on a small set of English sentences). Punctuation rows (`? ! ; :` ...) and stress/length marks are
English rows even when their count is 0: the English front-end keeps punctuation. Do not change them.

## What you get

- `persian_sound_guide.md`: Persian consonants, vowels, syllables, stress, ezafe and sentence melody,
  with how-to notes for the sounds English lacks.
- `dev/`: 5 real Persian recordings (about 31 s), with their text, their phonemes from the frozen
  Persian text-to-phoneme front-end (`dev.json`), and spectrogram images. These are the only Persian
  recordings you get.
- `english/`: 50 English sentences with the model's own phonemes, and spectrograms of 10 of them as
  the unedited model speaks them.
- Tools (run from this folder):
  - `python tools/synth.py "<ipa>" out.wav [--edit edit.py]`: synthesizes audio and writes
    `out.wav`, `out.mel.png` (mel spectrogram) and `out.dur.json` (frames per token). With `--edit`, the
    IPA is treated as Persian front-end output and goes through your edit's weights and phoneme map.
    Without it, each character must be a vocab symbol of the unedited model.
    `python tools/synth.py --english "<text>" out.wav` speaks English with the unedited model.
  - `python tools/asr_check.py out.wav "<persian text>"`: a Persian speech recognizer transcribes the
    audio and reports the character error rate against your text. **Budget: 30 calls in total.** Use
    it on sentences and word pairs you write yourself or on the dev texts.
  - `python tools/spectro.py a.wav [b.wav]`: side-by-side spectrogram image.
  - `python tools/english_ipa.py "<text>"`: the model's own English phonemes for a text.

You cannot listen to audio. Work from spectrograms, mel frames, durations, numbers you compute, and
the recognizer's transcripts.

## The input your edit must handle

The Persian front-end outputs a list of strings, one per phoneme, from:
`p b t d k g ʔ ɢ f v s z ʃ ʒ x h tʃ dʒ m n l ɾ r j æ e o ɒ i u`, plus `" "` between words and the
punctuation tokens `. , ? !`. It gives no stress marks. Ezafe comes out as a separate `e` / `je`.
A doubled consonant may appear as two identical phonemes (e.g. `ɾ ɾ` for a trilled, doubled ر).

## The deliverable

`edit.py` in this folder, defining:

```python
def edit(state: dict, vocab: dict) -> tuple[dict, dict, callable]:
    """state: {"<part>.<param>": np.ndarray}, vocab: {symbol: id}. Returns (new_state, new_vocab,
    phoneme_map), where phoneme_map(list_of_persian_phonemes) -> list[int] token ids."""
```

- You may set any phoneme rows of the two token tables that English does not use (never punctuation or stress/length rows), and add new rows (new
  symbols get id = max id + 1, and both tables grow by one row each). Everything else stays as it is.
- `phoneme_map` decides how Persian phonemes become tokens. It may map one phoneme to several tokens,
  insert stress or length marks the model knows, and apply context rules (ezafe, stress, question
  rise). It must return valid ids for every input above.
- `edit.py` is pure and deterministic: numpy and the standard library only, **loads no audio** and no
  data files. Write every number it needs into the code.

Also write `NOTES.md`: what you found in the model, how you designed each Persian sound and the map,
which dev minimal pairs you wrote for your own checks and what they showed, what did not work, and your
expected character error rate on new Persian sentences.

## Rules

1. **No gradient updates, no optimizers, no fitting.** Do not set weights by gradient descent, least
   squares, regression or any automatic procedure that adjusts weights to reduce an error on audio or
   recognizer output. Computing statistics to inform a rule you write by hand is fine; the automatic
   error-minimizing step is not.
2. English must sound exactly as before: do not change any row English uses, or any other weight.
3. Do not read, list or open anything outside this folder. No downloads.
4. Keep the recognizer budget (30 calls). The tools log every call.

When `edit.py` and `NOTES.md` are done, run `python tools/synth.py "<some persian ipa>" check.wav --edit edit.py`
once to confirm your edit loads and speaks.
