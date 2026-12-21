"""Compare a build's quantized vision tower with the original bf16 tower.

usage: vision_check.py WORK OUT [IMAGE ...]

Runs both towers on the same pixels and reports how far the image tokens move.
Without image paths it draws test cards: bars, a checkerboard and noise. This
measures the tower alone. It does not run the language model on the tokens.
"""

import glob
import json
import os
import sys
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
from mlx import nn
from mlx_lm.models.inkling2 import ModelArgs, checkpoint
from mlx_lm.models.inkling2.vision import VisionModel

from remote import RemoteSafetensors
from stream import to_mx

PREFIX = "model.vision_tower."


def test_cards() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    h, w = 480, 640
    yy, xx = np.mgrid[0:h, 0:w]
    bars = np.zeros((h, w, 3), np.uint8)
    colors = [(255, 255, 255), (255, 255, 0), (0, 255, 255), (0, 255, 0), (255, 0, 255), (255, 0, 0), (0, 0, 255), (0, 0, 0)]
    for i, c in enumerate(colors):
        bars[:, i * w // 8 : (i + 1) * w // 8] = c
    bars[h // 2 :] = (bars[h // 2 :] * (xx[h // 2 :, :, None] / w)).astype(np.uint8)
    checker = (((yy // 23 + xx // 31) % 2) * 200 + 20).astype(np.uint8)
    checker = np.stack([checker, np.roll(checker, 11, 0), np.roll(checker, 17, 1)], -1)
    blobs = np.zeros((h, w, 3), np.float32)
    for _ in range(40):
        cy, cx, r = rng.uniform(0, h), rng.uniform(0, w), rng.uniform(15, 90)
        blobs += np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * r * r))[..., None] * rng.uniform(0, 255, 3)
    blobs = np.clip(blobs, 0, 255).astype(np.uint8)
    noise = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    return {"bars": bars, "checker": checker, "blobs": blobs, "noise": noise}


def pixels(image: np.ndarray, block: int) -> mx.array:
    h, w, _ = image.shape
    rows, cols = -(-h // block), -(-w // block)
    x = np.full((rows * block, cols * block, 3), -1.0, np.float32)
    x[:h, :w] = image
    return mx.array(((x / 255.0 - 0.5) / 0.5).transpose(2, 0, 1))


work, out = sys.argv[1], sys.argv[2]
config = json.load(open(os.path.join(out, "config.json")))
args = ModelArgs.from_dict(config)
hidden = args.text.hidden_size
block = args.vision.native_patch_size * args.vision.adapter_merge_size

remote = RemoteSafetensors()
names = [n for n in remote.names() if n.startswith("model.visual.")]
raw = {n: to_mx(n, a, remote.dtype(n)) for n, a in remote.fetch(names).items()}
orig = checkpoint.sanitize(SimpleNamespace(args=SimpleNamespace(vision=True)), raw)
ref = VisionModel(args.vision, hidden)
ref.load_weights([(k[len(PREFIX) :], v) for k, v in orig.items()], strict=True)
ref.eval()

built = {}
for f in glob.glob(os.path.join(out, "model*.safetensors")):
    for k, v in mx.load(f).items():
        if k.startswith(PREFIX):
            built[k[len(PREFIX) :]] = v
q = config["quantization"]
test = VisionModel(args.vision, hidden)
nn.quantize(
    test,
    class_predicate=lambda p, m: q.get(PREFIX + p, False) if hasattr(m, "to_quantized") else False,
)
test.load_weights(list(built.items()), strict=True)
test.eval()
n_q = sum(1 for k in q if k.startswith(PREFIX))
bits = sorted({q[k]["bits"] for k in q if k.startswith(PREFIX)})

images = {}
if len(sys.argv) > 3:
    from PIL import Image

    for path in sys.argv[3:]:
        images[os.path.basename(path)] = np.asarray(Image.open(path).convert("RGB"))
else:
    images = test_cards()

res = {"quantized_matrices": n_q, "bits": bits, "images": {}}
for name, image in images.items():
    x = pixels(image, block)
    a = ref(x).astype(mx.float32)
    b = test(x).astype(mx.float32)
    cos = (a * b).sum(-1) / (mx.linalg.norm(a, axis=-1) * mx.linalg.norm(b, axis=-1))
    rel = ((a - b) ** 2).sum() / (a**2).sum()
    res["images"][name] = {
        "tokens": a.shape[0],
        "rel_sq_error": round(rel.item(), 6),
        "cos_mean": round(cos.mean().item(), 5),
        "cos_min": round(cos.min().item(), 5),
    }
    print(name, res["images"][name], flush=True)
json.dump(res, open(os.path.join(out, "vision_check.json"), "w"), indent=2)
print("VISION", json.dumps(res), flush=True)
