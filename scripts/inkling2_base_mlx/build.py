"""Write an MLX build of Inkling 2 Mini Base from the streamed checkpoint.

usage: build.py WORK OUT PLAN.json [N_CALIB_CHUNKS]

One sweep of the original model over calibration text. A layer's experts are
quantized on its last visit, when the original weights are in memory and all of
its inputs have been seen, and written as one shard. The rest of the model goes
into a last shard. `mlx_lm.load(OUT)` opens the result.

PLAN.json:
  {"experts": {"default": {"gate_up_proj": [3, 128, "gptq"], "down_proj": [3, 128, "gptq"]},
               "layers": {"20": {"gate_up_proj": [4, 128, "gptq"]}}},
   "prior_frac": 4.0, "damp": 1.0,
   "non_expert": {"default": 6, "lm_head": 6, "embed_tokens": 6, "vision_tower": 8}}
Methods: "gptq" rounds against calibration inputs, "rtn" is fitted rounding to
nearest and needs none, "native" keeps the checkpoint's own NVFP4 or MXFP8 matrix.

A second run on a finished OUT rewrites the expert shards one at a time. It
keeps the non-expert shard when the plan's "non_expert" section has not changed,
because rewriting that one needs 1.8 GB of free disk next to the old copy.

INK_ONLY_NON_EXPERT=1 keeps every expert shard of a finished OUT and rewrites
only the non-expert shard with the plan's "non_expert" section. With less free
disk than the shard needs, it deletes the old shard before writing the new one.
"""

import json
import os
import shutil
import sys
import time
from types import SimpleNamespace

import mlx.core as mx
import requests
from mlx_lm.models.inkling2 import Model, ModelArgs, checkpoint

import data
import quant
from calib import LayerInputs, quantize_layer
from remote import repo_url
from stream import State, Streamer

GROUP = 64  # group size of every non-expert matrix
SIDE_FILES = [
    "generation_config.json",
    "processor_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
]


def shard_name(i: int, n: int) -> str:
    return f"model-{i:05d}-of-{n:05d}.safetensors"


def save(path: str, arrays: dict) -> int:
    mx.eval(list(arrays.values()))
    tmp = path + ".tmp.safetensors"
    try:
        mx.save_safetensors(tmp, arrays, metadata={"format": "mlx"})
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)  # a full disk must not keep a half-written shard
        raise
    os.replace(tmp, path)
    return os.path.getsize(path)


def expert_plan(plan: dict, layer: int) -> dict:
    p = dict(plan["experts"]["default"])
    p.update(plan["experts"].get("layers", {}).get(str(layer), {}))
    return {k: tuple(v) for k, v in p.items()}


def switch_arrays(prefix: str, m) -> tuple[dict, dict]:
    arrays = {f"{prefix}.weight": m.weight, f"{prefix}.scales": m.scales}
    cfg = {"group_size": m.group_size, "bits": m.bits, "mode": m.mode}
    if m.get("biases") is not None:
        arrays[f"{prefix}.biases"] = m.biases
    if m.global_scale is not None:
        arrays[f"{prefix}.global_scale"] = m.global_scale
        cfg["global_scale"] = True
    return arrays, cfg


def quantize_2d(w: mx.array, bits: int) -> dict:
    """Fitted round-to-nearest for a Linear or Embedding weight [out, in]. Scales
    and biases are stored in bfloat16 so that the layer's output keeps the
    model's dtype, which the attention kernels require."""
    parts = []
    for a in range(0, w.shape[0], 8192):
        c, s, b = quant.rtn(w[a : a + 8192].astype(mx.float32), bits, GROUP, store=mx.bfloat16)
        parts.append((quant.pack_codes_mx(c, bits), s.astype(mx.bfloat16), b.astype(mx.bfloat16)))
        mx.eval(parts[-1])
    return {
        "weight": mx.concatenate([p[0] for p in parts]),
        "scales": mx.concatenate([p[1] for p in parts]),
        "biases": mx.concatenate([p[2] for p in parts]),
    }


def non_expert_bits(plan: dict, path: str) -> int | None:
    ne = plan["non_expert"]
    for key, bits in ne.items():
        if key != "default" and key in path:
            return bits
    if path.startswith("model.vision_tower."):
        return None
    return ne["default"]


def write_non_expert(st: Streamer, plan: dict, out: str, index: int, total: int, qcfg: dict) -> int:
    """Everything that is not a routed expert, the vision tower included."""
    raw = dict(st.raw)
    raw.update(st.fetch_raw([n for n in st.non_expert_names(vision=True) if n not in raw]))
    weights = checkpoint.sanitize(SimpleNamespace(args=SimpleNamespace(vision=True)), raw)
    del raw
    full = Model(ModelArgs.from_dict(st.config))  # only for its module tree, never evaluated
    arrays = dict(weights)
    for path, module in full.named_modules():
        if not hasattr(module, "to_quantized") or ".mlp.experts." in path:
            continue
        if "_message_gate." in path:
            continue  # the loop controllers stay as they are, as in mlx-lm
        bits = non_expert_bits(plan, path)
        w = weights.get(f"{path}.weight")
        if bits is None or w is None or w.ndim != 2 or w.shape[-1] % GROUP:
            continue
        for k, v in quantize_2d(w, bits).items():
            arrays[f"{path}.{k}"] = v
        qcfg[path] = {"group_size": GROUP, "bits": bits, "mode": "affine"}
    path = os.path.join(out, shard_name(index, total))
    mx.eval(list(arrays.values()))
    need = sum(a.nbytes for a in arrays.values())
    if os.path.exists(path) and shutil.disk_usage(out).free < need + (256 << 20):
        os.remove(path)  # no room for both copies; a failed write is repaired by running again
    return save(path, arrays)


def main() -> None:
    work, out, plan_path = sys.argv[1:4]
    n_calib = int(sys.argv[4]) if len(sys.argv) > 4 else 24
    plan = json.load(open(plan_path))
    os.makedirs(out, exist_ok=True)
    quant.self_test()
    mx.set_cache_limit(256 << 20)
    st = Streamer(work, cache=not plan.get("drop_cache"))
    cache = os.path.join(work, "non_expert.safetensors")
    if plan.get("drop_cache") and os.path.exists(cache):
        os.remove(cache)  # its 3.2 GB are in memory now, and the output needs the disk
    n_layers = st.args.text.num_hidden_layers
    total = n_layers + 1
    inputs: dict[int, LayerInputs] = {}
    seen = {i: 0 for i in range(n_layers)}
    qcfg, sizes = {}, {}
    state_path = os.path.join(out, "build_state.json")
    if os.path.exists(state_path):
        saved = json.load(open(state_path))
        qcfg, sizes = saved["qcfg"], {int(k): v for k, v in saved["sizes"].items()}
    # A finished build with the same non-expert plan keeps its last shard.
    kept_ne = {}
    last_shard = os.path.join(out, shard_name(total, total))
    old_plan, old_config = os.path.join(out, "quantization_plan.json"), os.path.join(out, "config.json")
    if all(os.path.exists(f) for f in (last_shard, old_plan, old_config)):
        if json.load(open(old_plan)).get("non_expert") == plan["non_expert"]:
            old_q = json.load(open(old_config))["quantization"]
            kept_ne = {k: v for k, v in old_q.items() if isinstance(v, dict) and ".mlp.experts." not in k}

    def needs_inputs(layer: int) -> bool:
        return layer not in sizes and any(m.startswith("gptq") for _, _, m in expert_plan(plan, layer).values())

    def write_layer(layer: int, mods: dict, t: float) -> None:
        arrays = {}
        for name in ("gate_up_proj", "down_proj"):
            prefix = f"model.language_model.layers.{layer}.mlp.experts.{name}"
            a, cfg = switch_arrays(prefix, mods[name])
            arrays.update(a)
            qcfg[prefix] = cfg
        sizes[layer] = save(os.path.join(out, shard_name(layer + 1, total)), arrays)
        json.dump({"qcfg": qcfg, "sizes": sizes}, open(state_path, "w"))
        print(f"layer {layer:2d} written {sizes[layer] / 1e9:.3f} GB in {time.time() - t:.0f}s", flush=True)

    def tap(v, si, moe, x):
        if not needs_inputs(v.layer):
            return
        # A core layer is visited three times. Keeping a third of the tokens of
        # each visit gives it as many samples as a layer that is visited once.
        n = st.visit_count[v.layer]
        keep = slice((v.loop_pass or 0) % n, None, n) if n > 1 else None
        inputs.setdefault(v.layer, LayerInputs()).add(moe, x, keep)

    def on_visit(v, native):
        seen[v.layer] += 1
        if seen[v.layer] < st.visit_count[v.layer] or v.layer in sizes:
            return
        t = time.time()
        li = inputs.pop(v.layer, None)
        if li is not None:
            li.finish(st.args.text.n_routed_experts)
        act = st.lm.layers[v.layer].mlp.experts.act_fn
        mods = quantize_layer(native, li, expert_plan(plan, v.layer), act,
                              prior_frac=plan.get("prior_frac", 4.0), damp=plan.get("damp", 0.01))
        write_layer(v.layer, mods, t)
        del li, mods
        mx.clear_cache()

    only_ne = os.environ.get("INK_ONLY_NON_EXPERT") == "1"
    if only_ne:
        old_q = json.load(open(old_config))["quantization"]
        qcfg = {k: v for k, v in old_q.items() if isinstance(v, dict) and ".mlp.experts." in k}
        sizes = {i: os.path.getsize(os.path.join(out, shard_name(i + 1, total))) for i in range(n_layers)}
        kept_ne = {}
        json.dump({"qcfg": qcfg, "sizes": sizes}, open(state_path, "w"))
    calibrated = any(needs_inputs(layer) for layer in range(n_layers))
    states = []
    if calibrated:
        chunks = data.calib_chunks(work, n_calib, 1024)
        states = [State(st.embed(mx.array(chunks[i : i + 8]))) for i in range(0, n_calib, 8)]
        mx.eval([s.h for s in states])
        st.drop_tables()
        st.sweep(states, lambda v: st.native_experts(v.layer), on_visit=on_visit, tap=tap)
    else:
        # Nothing needs activations, so there is no forward pass: fetch, round, write.
        for layer in range(n_layers):
            if layer in sizes:
                continue
            t = time.time()
            mods = quantize_layer(st.native_experts(layer), None, expert_plan(plan, layer), None)
            write_layer(layer, mods, t)
    del states
    mx.clear_cache()

    t = time.time()
    if kept_ne:
        qcfg.update(kept_ne)
        size = os.path.getsize(last_shard)
        print(f"non-expert shard kept, {size / 1e9:.3f} GB", flush=True)
    else:
        size = write_non_expert(st, plan, out, total, total, qcfg)
        print(f"non-expert shard {size / 1e9:.3f} GB in {time.time() - t:.0f}s", flush=True)

    config = {k: v for k, v in st.config.items() if k != "quantization_config"}
    config["quantization"] = {"group_size": GROUP, "bits": plan["non_expert"]["default"], "mode": "affine", **qcfg}
    config["quantization_config"] = config["quantization"]
    json.dump(config, open(os.path.join(out, "config.json"), "w"), indent=2)
    for name in SIDE_FILES:
        r = requests.get(repo_url(name), headers={"User-Agent": "curl"}, timeout=120)
        r.raise_for_status()
        open(os.path.join(out, name), "wb").write(r.content)
    json.dump(plan, open(os.path.join(out, "quantization_plan.json"), "w"), indent=2)
    os.remove(state_path)
    total_bytes = sum(sizes.values()) + size
    print(f"BUILD DONE {total_bytes / 1e9:.3f} GB", flush=True)


if __name__ == "__main__":
    main()
