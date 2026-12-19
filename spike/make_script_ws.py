"""SPIKE (throwaway). Build an editor workspace for a new script: python make_script_ws.py <name>"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
name = sys.argv[1]
LABEL = {"devanagari": "Devanagari (Hindi/Nepali/Marathi) digits ०–९", "chinese": "Chinese numerals 零 一 二 三 四 五 六 七 八 九"}[name]
WS = HERE / f"editor_ws_{name}"
(WS / "examples").mkdir(parents=True, exist_ok=True)
for f in ["base_weights.npz", "mnist_sample.npz"]:
    shutil.copy(HERE / "editor_ws" / f, WS / f)
src = (HERE / "editor_ws" / "numpy_forward.py").read_text(encoding="utf-8")
(WS / "numpy_forward.py").write_text(
    src.replace("persian.W", "new.W").replace("persian.b", "new.b").replace("persian_logits", "new_logits")
       .replace("Persian logits", "new-head logits"), encoding="utf-8")
shutil.copy(HERE / "script_descriptions" / f"{name}_digits.md", WS / f"{name}_digits.md")

d = np.load(HERE.parent / "data" / "processed" / f"{name}.npz")
sel = json.loads((HERE / "artifacts" / f"{name}_baselines.json").read_text())["photo_indices_in_pool"]
X, Y = d["x_pool"][sel], np.repeat(np.arange(10), 5)
assert (d["y_pool"][sel] == Y).all()
np.savez_compressed(WS / "examples.npz", x=X, y=Y)
cell = 116
sheet = np.full((10 * cell, 5 * cell), 80, np.uint8)
for c in range(10):
    for j in range(5):
        im = np.kron(X[c * 5 + j], np.ones((4, 4), np.uint8))
        sheet[c * cell + 2:c * cell + 114, j * cell + 2:j * cell + 114] = im
        Image.fromarray(im).save(WS / "examples" / f"digit{c}_ex{j}.png")
Image.fromarray(sheet).save(WS / "examples" / "contact_sheet_rows_are_digits_0_to_9.png")

task = (HERE / "editor_ws_img5" / "TASK.md").read_text(encoding="utf-8")
Name = name.capitalize()
for old, rep in [
    ("Persian handwritten digits ۰–۹ (class i = Persian\ndigit i)", f"handwritten {LABEL}\n(class i = the digit with value i)"),
    ("thousands of real Persian handwritten digits you have not seen", f"thousands of real handwritten {Name} digits by writers you have not seen"),
    ("five ۷ examples and\n   never on ۸, so give it +3 for ۷ and -2 for ۸", "five class-7 examples and\n   never on class 8, so give it +3 for 7 and -2 for 8"),
    ("persian_examples.npz", "examples.npz"), ("persian_digits.md", f"{name}_digits.md"),
    ("persian.W", "new.W"), ("persian.b", "new.b"), ("persian_logits", "new_logits"),
    ("spike/editor_ws_img5", f"spike/editor_ws_{name}"), ("Persian", Name)]:
    assert old in task, old
    task = task.replace(old, rep)
(WS / "TASK.md").write_text(task, encoding="utf-8")
left = [w for w in ["persian", "Persian", "۰", "img5"] if w in task]
print(WS, "leftover words:", left)
