#!/usr/bin/env python3
"""pdl_sass_scan.py <obj_dir> [--arch <arch>] [--summary] [--suspects]

Checks the PDL load rule (common.cuh, next to LOOPY_PDL_ENTRY) in the built CUDA objects.
For every kernel whose SASS contains ACQBULK (griddepcontrol.wait) it lists the global loads by
source line (nvdisasm -gi line info, innermost frame inside the kernels dir) and by kind:

  NC     LDG...CONSTANT (ld.global.nc, __ldg or const __restrict__): allowed for weights only
  CA     LDG...STRONG.SM (ld.global.ca, __ldca, loopy_ld_act): L1-cached, coherent after the wait
  CG     LDG...STRONG.GPU (ld.global.cg, __ldcg): L2 only
  LD     plain LDG (ld.global, a weak load the compiler did not mark read-only)
  GEN    generic LD (ld with no state space, a weak load), never non-coherent

and whether each load comes before (pre) or after (post) the ACQBULK in program order.

--arch      restrict the scan to cubins matching a target SM arch (e.g. sm_120 or 120).
--summary   one line per kernel: post-wait counts of NC / CA / CG / LD / GEN and pre-wait loads.
--suspects  only post-wait NC loads and pre-wait loads whose source line does not name a known
            weight or immutable table (WEIGHT_RE below). Exits 1 if there are any, so a new
            kernel that reads an activation through __ldg shows up. Review hits by hand: the
            regex is a name heuristic, not a proof.

Run on the box: obj dir is target/release/build/loopy-cuda-*/out. Needs cuobjdump and nvdisasm
(NVDISASM=... if nvdisasm is not on PATH).
"""
import collections
import glob
import os
import re
import subprocess
import sys
import tempfile

# Source-line names of weights and immutable tables in the PDL kernels. The IMRoPE lines are the
# sincosf Payne-Hanek table (__cudart_i2opi_f) and the embed lines read the Q8_0 embedding.
WEIGHT_RE = re.compile(
    r"r_qs|r_sc|__ldg\(&wq\[|w_scales|__ldg\(&w4\[|__ldg\(&w8\[|w_qs|conv_w|_norm\[|ssm_a|dt_bias"
    r"|nk_ptr|nq_ptr|nc_ptr|mult\[|vocab\[|offs\[|_dm\[|dm\[|d_arr\[|scales\[|w_u2|embd_|qp\[sub\]"
    r"|sh_gate_inp|ws\[|w4\[|w8\[|w8_0\[|w_bf16|r_qs0|r_sc0|g_qs|g_sc|u_qs|u_sc|w_reg|pw\[|pq\[|pd\["
    r"|body\(b\)|qwen4_moe_dot_row_warp|qwen4_dot2_q8_row_warp|halfwarp|apply_qwen4_partial_imrope"
    r"|sc_dm|scdm|qwen4_ldg256|kQwen4ImropeInvFreq1e7|qwen4_moe_down_routed_px_acc|qwen4_moe_down_routed_t2_px_acc|qwen4_moe_gate_up_q4_k_nb8_ldg256|qwen4_moe_down_q4_k_direct_ldg256|qwen4_moe_gate_up_q4_k_nb8_direct_ldg256"
    r"|q4_qs\[|q5_qs\[|q5_qh\[|q8_wq\[|sh_sc\[|sh_w2\["
    # Inkling 2 kernels route every weight and constant-table load through ink2_ldw / ink2b_ldw / pf_ldw.
    r"|ink2_ldw|ink2b_ldw|ink2b_embed_val|pf_ldw|ink2_unit_load|ink2_row_acc|ink2_embed_val|pf_embed_val|bgemm_body|ink2_topk_cta"
    # Decode units: ink2_unit_raw and ink2_rows_acc load weight units, ink2_row_f and ink2_ctrl_w
    # F32 or BF16 matrix rows, and the mix helpers only take the column query and gamma by NC.
    r"|ink2_unit_raw|ink2_rows_acc|ink2_row_f\(|ink2_ctrl_w\(|ink2_mix_prep\(|ink2_mix_col_body\b"
    # DSpark drafter helpers only load immutable drafter weights and trig tables through __ldg.
    r"|ds_ldw|ds_elem|ds_row_dot|ds_unit_load|ds_rope_pair"
)


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(2)
    objdir = sys.argv[1]
    summary = "--summary" in sys.argv
    suspects = "--suspects" in sys.argv
    arch_filters = None
    if "--arch" in sys.argv:
        idx = sys.argv.index("--arch")
        if idx + 1 >= len(sys.argv):
            print("Missing value for --arch", file=sys.stderr)
            sys.exit(2)
        raw_arch = sys.argv[idx + 1].strip()
        arch = raw_arch if raw_arch.startswith("sm_") else (f"sm_{raw_arch}" if raw_arch.rstrip("a").isdigit() else raw_arch)
        arch_filters = (f".{arch}.cubin",) if arch.endswith("a") else (f".{arch}.cubin", f".{arch}a.cubin")
    nvd = os.environ.get("NVDISASM", "nvdisasm")
    tmp = tempfile.mkdtemp()
    src_cache = {}

    def src_line(path, n):
        if path not in src_cache:
            try:
                src_cache[path] = open(path).read().split("\n")
            except OSError:
                src_cache[path] = []
        lines = src_cache[path]
        return lines[n - 1].strip()[:110] if 0 < n <= len(lines) else ""

    loc_re = re.compile(r'File "([^"]+)", line (\d+)')
    n_bad = 0
    for obj in sorted(glob.glob(os.path.join(objdir, "*.cu.o"))):
        base = os.path.basename(obj)
        d = os.path.join(tmp, base)
        os.makedirs(d, exist_ok=True)
        subprocess.run(["cuobjdump", "-xelf", "all", os.path.abspath(obj)], cwd=d, capture_output=True)
        for cubin in sorted(glob.glob(os.path.join(d, "*.cubin"))):
            cubin_name = os.path.basename(cubin)
            if arch_filters and not any(cubin_name.endswith(sfx) for sfx in arch_filters):
                continue
            out = subprocess.run([nvd, "-gi", cubin], capture_output=True, text=True).stdout
            funcs = collections.OrderedDict()
            func = None
            cur = ()
            in_loc = False
            for ln in out.splitlines():
                m = re.match(r"\s*\.text\.(\S+):", ln)
                if m:
                    func = m.group(1)
                    funcs[func] = []
                    cur = ()
                    in_loc = False
                    continue
                if "//## File" in ln:
                    if not in_loc:
                        cur = ()
                        in_loc = True
                    for p, n in loc_re.findall(ln):
                        item = (p, int(n))
                        if item not in cur:
                            cur = cur + (item,)
                    continue
                if func and re.search(r"/\*[0-9a-f]{4,}\*/", ln):
                    in_loc = False
                    funcs[func].append((re.sub(r"/\*[0-9a-f]+\*/", "", ln).strip(), cur))
            for f, ins in funcs.items():
                if not any("ACQBULK" in i for i, _ in ins):
                    continue
                seen = False
                c = collections.Counter()
                for i, src in ins:
                    if "ACQBULK" in i:
                        seen = True
                    m = re.search(r"\b(LDG\S*|LD\.\S*)", i)
                    if not m:
                        continue
                    op = m.group(1)
                    if op.startswith("LD."):
                        kind = "GEN"
                    elif "CONSTANT" in op:
                        kind = "NC"
                    elif "STRONG.SM" in op:
                        kind = "CA"
                    elif "STRONG" in op:
                        kind = "CG"
                    else:
                        kind = "LD"
                    own = tuple((p, n) for p, n in src if "/kernels/" in p)
                    stack = own if own else (src[:1] if src else ())
                    c[(stack, kind, "post" if seen else "pre", op)] += 1
                if summary:
                    k = collections.Counter()
                    for (_, kind, ph, _), n in c.items():
                        k[kind if ph == "post" else "pre"] += n
                    print(f"{base:16s} {cubin_name:22s} {f[:90]:90s} post NC={k['NC']:4d} CA={k['CA']:4d} CG={k['CG']:4d} LD={k['LD']:4d} GEN={k['GEN']:4d} pre={k['pre']}")
                    continue
                rows = []
                for (stack, kind, ph, op), n in sorted(c.items(), key=lambda kv: (kv[0][0][0] if kv[0][0] else ("", 0), kv[0][1])):
                    if suspects:
                        if not ((kind == "NC" and ph == "post") or ph == "pre") or any(WEIGHT_RE.search(src_line(p, n)) for p, n in stack):
                            continue
                        n_bad += n
                    disp = stack[1] if len(stack) >= 2 and "return __ldg" in src_line(*stack[0]) else (stack[0] if stack else None)
                    text = src_line(*disp) if disp else ""
                    where = f"{os.path.basename(disp[0])}:{disp[1]}" if disp else "?"
                    rows.append(f"   {kind} {ph:4s} {op:22s} x{n:<3d} {where:22s} | {text}")
                if rows or not suspects:
                    print(f"## {base} [{cubin_name}] {f}")
                    print("\n".join(rows))
    if suspects:
        print(f"suspect loads: {n_bad}")
        sys.exit(1 if n_bad else 0)


if __name__ == "__main__":
    main()
