"""Smoke test using the labeled figure embedded in the local M1L2 notebook."""
import base64
import io
import json

from PIL import Image
from model import ROOT, load_model, predict

notebook = next((ROOT.parent / "Notebooks").glob("*M1L2*"))
outputs = json.loads(notebook.read_text(encoding="utf8"))["cells"][27]["outputs"]
png = next(o["data"]["image/png"] for o in outputs if "image/png" in o.get("data", {}))
figure = Image.open(io.BytesIO(base64.b64decode(png)))
assert figure.size == (950, 495), "Notebook figure changed"
samples = [figure.crop((x, y, x+202, y+202)) for y in (31, 283) for x in (10, 253, 495, 738)]
scores = predict(load_model(), samples)
print(scores)
assert scores.argmax(1).tolist() == [1, 1, 1, 0, 0, 1, 0, 1]
