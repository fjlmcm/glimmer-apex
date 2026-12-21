// Peak throughput of the matrix paths on this GPU: simdgroup 8x8 MMA in every type pair that
// compiles, with operands in registers and with operands loaded from threadgroup memory, plus
// scalar f32 and half2 FMA chains. Run on the box: `swiftc -O bench/mac/mma_peak.swift -o /tmp/mma && /tmp/mma`
// (under the GPU lock).
import Foundation
import Metal

let dev = MTLCreateSystemDefaultDevice()!
print("device", dev.name)
let q = dev.makeCommandQueue()!

func one(_ a: String) -> String { a == "float" ? "1.0f" : "\(a)(1.0f)" }

func mmaSrc(_ name: String, _ A: String, _ C: String, _ tgload: Bool) -> String {
  let body: String
  if !tgload {
    body = """
    simdgroup_\(A)8x8 a = simdgroup_\(A)8x8(\(A)(1.0f + float(gid) * 1e-9f));
    simdgroup_\(A)8x8 b = simdgroup_\(A)8x8(\(A)(0.5f));
    simdgroup_\(C)8x8 c0(0), c1(0), c2(0), c3(0), c4(0), c5(0), c6(0), c7(0);
    for (uint i = 0; i < iters; ++i) {
      simdgroup_multiply_accumulate(c0, a, b, c0);
      simdgroup_multiply_accumulate(c1, a, b, c1);
      simdgroup_multiply_accumulate(c2, a, b, c2);
      simdgroup_multiply_accumulate(c3, a, b, c3);
      simdgroup_multiply_accumulate(c4, a, b, c4);
      simdgroup_multiply_accumulate(c5, a, b, c5);
      simdgroup_multiply_accumulate(c6, a, b, c6);
      simdgroup_multiply_accumulate(c7, a, b, c7);
    }
    """
  } else {
    // Each simdgroup owns a 32x32 output tile (4x4 accumulators). Per k step of 8 it loads
    // 4 A and 4 B fragments from threadgroup memory and issues 16 MMAs.
    body = """
    threadgroup \(A) As[4][256];
    threadgroup \(A) Bs[4][256];
    for (uint i = lane; i < 256; i += 32) { As[sg][i] = \(A)(float(i) * 0.001f); Bs[sg][i] = \(A)(float(i) * 0.002f); }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_\(C)8x8 c[16];
    for (uint i = 0; i < 16; ++i) c[i] = simdgroup_\(C)8x8(0);
    for (uint i = 0; i < iters; ++i) {
      simdgroup_\(A)8x8 a[4], b[4];
      uint o = (i & 1u) * 0u;
      for (uint j = 0; j < 4; ++j) { simdgroup_load(a[j], &As[sg][j * 64 + o], 8); simdgroup_load(b[j], &Bs[sg][j * 64 + o], 8, ulong2(0, 0), true); }
      for (uint j = 0; j < 4; ++j) for (uint k = 0; k < 4; ++k) simdgroup_multiply_accumulate(c[j * 4 + k], a[j], b[k], c[j * 4 + k]);
    }
    simdgroup_\(C)8x8 c0 = c[0];
    for (uint i = 1; i < 16; ++i) simdgroup_multiply_accumulate(c0, simdgroup_\(A)8x8(\(A)(1.0f)), c0, c[i]);
    simdgroup_\(C)8x8 c1 = c0, c2 = c0, c3 = c0, c4 = c0, c5 = c0, c6 = c0, c7 = c0;
    """
  }
  return """
  #include <metal_stdlib>
  using namespace metal;
  kernel void \(name)(device float* out [[buffer(0)]], constant uint& iters [[buffer(1)]],
      uint gid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
      uint sg [[simdgroup_index_in_threadgroup]]) {
    \(body)
    threadgroup \(C) st[4][64];
    simdgroup_\(C)8x8 s = c0;
    simdgroup_\(A)8x8 one = simdgroup_\(A)8x8(\(A)(1.0f));
    simdgroup_multiply_accumulate(s, one, c1, s);
    simdgroup_multiply_accumulate(s, one, c2, s);
    simdgroup_multiply_accumulate(s, one, c3, s);
    simdgroup_multiply_accumulate(s, one, c4, s);
    simdgroup_multiply_accumulate(s, one, c5, s);
    simdgroup_multiply_accumulate(s, one, c6, s);
    simdgroup_multiply_accumulate(s, one, c7, s);
    simdgroup_store(s, &st[sg][0], 8);
    if (lane == 0) out[gid / 32] = float(st[sg][0]);
  }
  """
}

let fmaSrc = """
  #include <metal_stdlib>
  using namespace metal;
  kernel void fma_f32(device float* out [[buffer(0)]], constant uint& iters [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
    float a0 = float(gid) * 1e-7f, a1 = a0 + 1, a2 = a0 + 2, a3 = a0 + 3, a4 = a0 + 4, a5 = a0 + 5, a6 = a0 + 6, a7 = a0 + 7;
    float b = 0.999f, c = 1e-3f;
    for (uint i = 0; i < iters; ++i) {
      a0 = fma(a0, b, c); a1 = fma(a1, b, c); a2 = fma(a2, b, c); a3 = fma(a3, b, c);
      a4 = fma(a4, b, c); a5 = fma(a5, b, c); a6 = fma(a6, b, c); a7 = fma(a7, b, c);
    }
    out[gid] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
  }
  kernel void fma_f16(device float* out [[buffer(0)]], constant uint& iters [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
    half2 a0 = half2(float(gid) * 1e-7f), a1 = a0 + 1, a2 = a0 + 2, a3 = a0 + 3, a4 = a0 + 4, a5 = a0 + 5, a6 = a0 + 6, a7 = a0 + 7;
    half2 b = 0.999h, c = 1e-3h;
    for (uint i = 0; i < iters; ++i) {
      a0 = fma(a0, b, c); a1 = fma(a1, b, c); a2 = fma(a2, b, c); a3 = fma(a3, b, c);
      a4 = fma(a4, b, c); a5 = fma(a5, b, c); a6 = fma(a6, b, c); a7 = fma(a7, b, c);
    }
    half2 s = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
    out[gid] = float(s.x + s.y);
  }
  """

func run(_ source: String, _ fn: String, iters: UInt32, tgs: Int, tpt: Int, flopsPerThreadIter: Double, label: String) {
  do {
    let lib = try dev.makeLibrary(source: source, options: MTLCompileOptions())
    let pso = try dev.makeComputePipelineState(function: lib.makeFunction(name: fn)!)
    let out = dev.makeBuffer(length: tgs * tpt * 4, options: .storageModeShared)!
    var it = iters
    var times: [Double] = []
    for _ in 0..<7 {
      let cb = q.makeCommandBuffer()!
      let enc = cb.makeComputeCommandEncoder()!
      enc.setComputePipelineState(pso)
      enc.setBuffer(out, offset: 0, index: 0)
      enc.setBytes(&it, length: 4, index: 1)
      enc.dispatchThreadgroups(MTLSize(width: tgs, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: tpt, height: 1, depth: 1))
      enc.endEncoding()
      cb.commit()
      cb.waitUntilCompleted()
      times.append(cb.gpuEndTime - cb.gpuStartTime)
    }
    times.sort()
    let flops = Double(tgs * tpt) * Double(iters) * flopsPerThreadIter
    print(String(format: "%@  best %.3f ms  %.2f TFLOPS  (median %.2f)", label.padding(toLength: 34, withPad: " ", startingAt: 0),
                 times[0] * 1e3, flops / times[0] / 1e12, flops / times[3] / 1e12))
  } catch {
    print(label, "FAILED:", error)
  }
}

let tgs = 4096
// Register MMA: 8 MMAs x 1024 flop per simdgroup and iteration = 256 flop per thread.
for (a, c) in [("float", "float"), ("half", "half"), ("half", "float"), ("bfloat", "float"), ("bfloat", "bfloat")] {
  run(mmaSrc("mma", a, c, false), "mma", iters: 4096, tgs: tgs, tpt: 128, flopsPerThreadIter: 256, label: "reg mma \(a)->\(c)")
}
// Threadgroup-fed 32x32 tiles: 16 MMAs per simdgroup and iteration = 512 flop per thread.
for (a, c) in [("float", "float"), ("half", "half"), ("half", "float"), ("bfloat", "float")] {
  run(mmaSrc("mma", a, c, true), "mma", iters: 2048, tgs: tgs, tpt: 128, flopsPerThreadIter: 512, label: "tg-fed 32x32 mma \(a)->\(c)")
}
run(fmaSrc, "fma_f32", iters: 8192, tgs: tgs, tpt: 256, flopsPerThreadIter: 16, label: "scalar fma f32, 8 chains")
run(fmaSrc, "fma_f16", iters: 8192, tgs: tgs, tpt: 256, flopsPerThreadIter: 32, label: "half2 fma, 8 chains")
