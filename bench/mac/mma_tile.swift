// Inner-loop ceiling of f32 simdgroup GEMM tiles fed from threadgroup memory: a simdgroup owns
// an (8*FM) x (8*FN) block of C, loads FM A and FN B fragments per k step of 8 and issues
// FM*FN MMAs. No global loads, so this is the best a prefill GEMM with that register tile can do.
// Run on the box: `swiftc -O bench/mac/mma_tile.swift -o /tmp/mma_tile && /tmp/mma_tile`.
import Foundation
import Metal

let dev = MTLCreateSystemDefaultDevice()!
let q = dev.makeCommandQueue()!

func src(fm: Int, fn: Int, ty: String, ld: Int, unroll: Bool) -> String {
  var decl = ""
  var loads = ""
  var mmas = ""
  var red = ""
  for i in 0..<fm { decl += "simdgroup_\(ty)8x8 a\(i);\n"; loads += "simdgroup_load(a\(i), As + \(i * 8 * ld) + kk, \(ld));\n" }
  for j in 0..<fn { decl += "simdgroup_\(ty)8x8 b\(j);\n"; loads += "simdgroup_load(b\(j), Bs + \(j * 8 * ld) + kk, \(ld), ulong2(0, 0), true);\n" }
  for i in 0..<fm {
    for j in 0..<fn {
      decl += "simdgroup_float8x8 c\(i)_\(j) = simdgroup_float8x8(0);\n"
      mmas += "simdgroup_multiply_accumulate(c\(i)_\(j), a\(i), b\(j), c\(i)_\(j));\n"
      red += "simdgroup_multiply_accumulate(s, one, c\(i)_\(j), s);\n"
    }
  }
  return """
  #include <metal_stdlib>
  using namespace metal;
  kernel void k(device float* out [[buffer(0)]], constant uint& iters [[buffer(1)]],
      uint gid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
      uint sg [[simdgroup_index_in_threadgroup]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup \(ty) Ab[4 * \(fm * 8 * ld)];
    threadgroup \(ty) Bb[4 * \(fn * 8 * ld)];
    for (uint i = tid; i < 4 * \(fm * 8 * ld); i += 128) Ab[i] = \(ty)(float(i % 97) * 0.01f);
    for (uint i = tid; i < 4 * \(fn * 8 * ld); i += 128) Bb[i] = \(ty)(float(i % 89) * 0.01f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup const \(ty)* As = Ab + sg * \(fm * 8 * ld);
    threadgroup const \(ty)* Bs = Bb + sg * \(fn * 8 * ld);
    \(decl)
    for (uint i = 0; i < iters; ++i) {
      \(unroll ? "#pragma unroll" : "")
      for (uint kk = 0; kk < \(ld); kk += 8) {
        \(loads)
        \(mmas)
      }
    }
    simdgroup_float8x8 s = simdgroup_float8x8(0);
    simdgroup_float8x8 one = simdgroup_float8x8(1);
    \(red)
    threadgroup float st[4][64];
    simdgroup_store(s, &st[sg][0], 8);
    if (lane == 0) out[gid / 32] = st[sg][0];
  }
  """
}

func run(fm: Int, fn: Int, ty: String = "float", ld: Int = 32, unroll: Bool = true) {
  let label = "\(ty) \(8 * fm)x\(8 * fn) per simdgroup, ld \(ld)\(unroll ? "" : " no-unroll")"
  do {
    let lib = try dev.makeLibrary(source: src(fm: fm, fn: fn, ty: ty, ld: ld, unroll: unroll), options: MTLCompileOptions())
    let pso = try dev.makeComputePipelineState(function: lib.makeFunction(name: "k")!)
    let tgs = 4096
    let out = dev.makeBuffer(length: tgs * 128 * 4, options: .storageModeShared)!
    var it: UInt32 = UInt32(max(1, 16384 / (fm * fn * ld / 8)))
    var times: [Double] = []
    for _ in 0..<5 {
      let cb = q.makeCommandBuffer()!
      let enc = cb.makeComputeCommandEncoder()!
      enc.setComputePipelineState(pso)
      enc.setBuffer(out, offset: 0, index: 0)
      enc.setBytes(&it, length: 4, index: 1)
      enc.dispatchThreadgroups(MTLSize(width: tgs, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
      enc.endEncoding()
      cb.commit()
      cb.waitUntilCompleted()
      times.append(cb.gpuEndTime - cb.gpuStartTime)
    }
    times.sort()
    let mmasPerSg = Double(Int(it) * (ld / 8) * fm * fn)
    let flops = Double(tgs * 4) * mmasPerSg * 1024.0
    print(String(format: "%@ %.2f TFLOPS (threads/tg max %d)", label.padding(toLength: 44, withPad: " ", startingAt: 0),
                 flops / times[1] / 1e12, pso.maxTotalThreadsPerThreadgroup))
  } catch {
    print(label, "FAILED", error)
  }
}

for (fm, fn) in [(1, 1), (2, 2), (2, 4), (4, 2), (4, 4), (2, 8), (8, 2)] {
  run(fm: fm, fn: fn)
}
run(fm: 2, fn: 2, ld: 36)
run(fm: 4, fn: 4, ld: 36)
run(fm: 2, fn: 4, ld: 40)
run(fm: 4, fn: 4, unroll: false)
run(fm: 4, fn: 4, ty: "half")
run(fm: 2, fn: 2, ty: "half")
