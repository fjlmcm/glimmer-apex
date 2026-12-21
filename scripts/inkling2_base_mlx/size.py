"""Size of a plan in GB, without touching any weights. usage: size.py PLAN.json"""

import json
import sys

D, FF, E, L, VOCAB = 2304, 1152, 128, 24, 201024
EXPERT = {"gate_up_proj": E * 2 * FF * D, "down_proj": E * D * FF}
ATTN = 3072 * D * 3 + 1024 * D * 2 + 384 * D + 24 * D  # q, o, gate, k, v, r, sink
VISION = 318_256_128
FLOAT_GB = 0.13  # routers, loop controllers, norms, convolutions, queries


def bpw(bits: int, group: int, method: str, layer: int) -> float:
    if method == "native":
        return 4.5 if layer < 20 else 8.25
    return bits + 32 / group


plan = json.load(open(sys.argv[1]))
total = 0.0
for layer in range(L):
    p = dict(plan["experts"]["default"])
    p.update(plan["experts"].get("layers", {}).get(str(layer), {}))
    for name, n in EXPERT.items():
        total += n * bpw(*p[name], layer) / 8
experts = total / 1e9
ne = plan["non_expert"]
attn = L * ATTN * (ne["default"] + 0.5) / 8 / 1e9
tables = VOCAB * D * ((ne.get("embed_tokens", ne["default"]) + 0.5) + (ne.get("lm_head", ne["default"]) + 0.5)) / 8 / 1e9
vision = VISION * ((ne["vision_tower"] + 0.5) if "vision_tower" in ne else 16) / 8 / 1e9
total = experts + attn + tables + vision + FLOAT_GB
print(f"experts {experts:.2f}  attention {attn:.2f}  embed+head {tables:.2f}  vision {vision:.2f}  "
      f"float {FLOAT_GB:.2f}  total {total:.2f} GB = {total * 1e9 / 2**30:.2f} GiB")
