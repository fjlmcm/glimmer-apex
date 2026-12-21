"""Check the streamed reference model: a known completion and a perplexity."""

import sys
import time

import mlx.core as mx
import numpy as np

import data
from stream import State, Streamer

work = sys.argv[1]
st = Streamer(work)
tok = data.tokenizer(work)
print("non-expert loaded, active GB", mx.get_active_memory() / 1e9, flush=True)

prompt = tok.encode("The capital of France is", add_special_tokens=False).ids
chunk = data.eval_chunks(work, 1, 1024)[0]
states = [State(st.embed(mx.array([prompt]))), State(st.embed(mx.array(chunk[None])))]

t = time.time()
outs = st.sweep(states, lambda v: st.native_experts(v.layer))
print(f"sweep {time.time() - t:.0f}s, read {st.remote.bytes_read / 1e9:.1f} GB, peak GB {mx.get_peak_memory() / 1e9:.2f}")

lg = st.logits(outs[0][0, -1])
top = np.argsort(-np.array(lg))[:5]
print("next after 'The capital of France is':", [tok.decode([int(i)]) for i in top])

lg = st.logits(outs[1][0])
lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
tgt = mx.array(chunk[1:])
nll = -mx.take_along_axis(lp[:-1], tgt[:, None], axis=-1)[:, 0]
print("ppl all", float(mx.exp(nll.mean())), "ppl second half", float(mx.exp(nll[512:].mean())))
