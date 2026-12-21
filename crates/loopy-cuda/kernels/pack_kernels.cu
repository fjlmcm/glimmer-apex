#include "common.cuh"

// Converts raw GGUF Q4_0 [n_rows, n_blocks * 18B] to packed uint4 + f16 scales at dst row_offset.
__global__ void repack_q4_0_raw_to_cuda_kernel(
    const uint8_t* __restrict__ raw_src,
    uint4* __restrict__ dst_qs,
    __half* __restrict__ dst_scales,
    uint32_t n_rows,
    uint32_t n_blocks,
    uint32_t dst_row_offset
) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t total = n_rows * n_blocks;
    if (tid >= total) {
        return;
    }
    const uint32_t r = tid / n_blocks;
    const uint32_t b = tid % n_blocks;
    const uint8_t* blk = raw_src + (static_cast<size_t>(r) * n_blocks + b) * 18;

    __half d_h;
    memcpy(&d_h, blk, 2);

    uint8_t q[32];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        uint8_t byte = blk[2 + j];
        q[j] = byte & 0x0F;
        q[j + 16] = byte >> 4;
    }

    uint32_t w[4];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        int base = g * 8;
        w[g] = static_cast<uint32_t>(q[base])
             | (static_cast<uint32_t>(q[base + 2]) << 4)
             | (static_cast<uint32_t>(q[base + 4]) << 8)
             | (static_cast<uint32_t>(q[base + 6]) << 12)
             | (static_cast<uint32_t>(q[base + 1]) << 16)
             | (static_cast<uint32_t>(q[base + 3]) << 20)
             | (static_cast<uint32_t>(q[base + 5]) << 24)
             | (static_cast<uint32_t>(q[base + 7]) << 28);
    }

    const size_t dst_idx = static_cast<size_t>(dst_row_offset + r) * n_blocks + b;
    dst_scales[dst_idx] = d_h;
    dst_qs[dst_idx] = make_uint4(w[0], w[1], w[2], w[3]);
}

// Converts raw GGUF Q6_K [n_rows, n_blocks * 210B] to SOA ql / qh / scales / d.
__global__ void repack_q6_k_raw_to_cuda_kernel(
    const uint8_t* __restrict__ raw_src,
    uint8_t* __restrict__ dst_ql,
    uint8_t* __restrict__ dst_qh,
    int8_t* __restrict__ dst_scales,
    __half* __restrict__ dst_d,
    uint32_t n_rows,
    uint32_t n_blocks
) {
    const uint32_t blk_idx = blockIdx.x;
    if (blk_idx >= n_rows * n_blocks) {
        return;
    }
    const uint8_t* blk = raw_src + static_cast<size_t>(blk_idx) * 210;
    const uint32_t lane = threadIdx.x;
    if (lane < 32) {
        uint32_t* ql_u32 = reinterpret_cast<uint32_t*>(dst_ql + static_cast<size_t>(blk_idx) * 128);
        uint32_t src_w;
        memcpy(&src_w, blk + lane * 4, 4);
        ql_u32[lane] = src_w;
    }
    if (lane < 16) {
        uint32_t* qh_u32 = reinterpret_cast<uint32_t*>(dst_qh + static_cast<size_t>(blk_idx) * 64);
        uint32_t src_w;
        memcpy(&src_w, blk + 128 + lane * 4, 4);
        qh_u32[lane] = src_w;

        dst_scales[static_cast<size_t>(blk_idx) * 16 + lane] = static_cast<int8_t>(blk[192 + lane]);
    }
    if (lane == 0) {
        __half dh;
        memcpy(&dh, blk + 208, 2);
        dst_d[blk_idx] = dh;
    }
}

// Repacks Q8_0 [n_rows, n_blocks * 34B] -> CudaQ4_0 (for L2-resident MTP drafter).
__global__ void repack_q8_0_to_cuda_q4_0_kernel(
    const uint8_t* __restrict__ raw_q8,
    uint4* __restrict__ dst_qs,
    __half* __restrict__ dst_scales,
    uint32_t n_rows,
    uint32_t n_blocks
) {
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_rows * n_blocks) {
        return;
    }
    const uint8_t* blk = raw_q8 + static_cast<size_t>(tid) * 34;
    __half d8_h;
    memcpy(&d8_h, blk, 2);
    const float d8 = __half2float(d8_h);
    const int8_t* qs8 = reinterpret_cast<const int8_t*>(blk + 2);

    float vals[32];
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        float v = d8 * static_cast<float>(qs8[j]);
        vals[j] = v;
        amax = fmaxf(amax, fabsf(v));
    }
    const float d4 = (amax > 0.0f) ? (amax / 7.5f) : 0.0f;
    const float inv_d4 = (d4 != 0.0f) ? (1.0f / d4) : 0.0f;
    const __half d4_h = __float2half_rn(d4);

    uint8_t q[32];
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        int qi = static_cast<int>(floorf(vals[j] * inv_d4 + 8.5f));
        if (qi < 0) qi = 0;
        if (qi > 15) qi = 15;
        q[j] = static_cast<uint8_t>(qi);
    }

    uint32_t w[4];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        int base = g * 8;
        w[g] = static_cast<uint32_t>(q[base])
             | (static_cast<uint32_t>(q[base + 2]) << 4)
             | (static_cast<uint32_t>(q[base + 4]) << 8)
             | (static_cast<uint32_t>(q[base + 6]) << 12)
             | (static_cast<uint32_t>(q[base + 1]) << 16)
             | (static_cast<uint32_t>(q[base + 3]) << 20)
             | (static_cast<uint32_t>(q[base + 5]) << 24)
             | (static_cast<uint32_t>(q[base + 7]) << 28);
    }
    dst_scales[tid] = d4_h;
    dst_qs[tid] = make_uint4(w[0], w[1], w[2], w[3]);
}

__global__ void repack_f32_to_f16_kernel(
    const float* __restrict__ src,
    __half* __restrict__ dst,
    uint32_t count
) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        dst[idx] = __float2half_rn(src[idx]);
    }
}

extern "C" void launch_repack_q4_0_raw_to_cuda(
    cudaStream_t stream,
    const uint8_t* raw_src,
    uint4* dst_qs,
    __half* dst_scales,
    uint32_t n_rows,
    uint32_t n_blocks,
    uint32_t dst_row_offset
) {
    const uint32_t total = n_rows * n_blocks;
    if (total == 0) return;
    const int threads = 256;
    const int blocks = (total + threads - 1) / threads;
    repack_q4_0_raw_to_cuda_kernel<<<blocks, threads, 0, stream>>>(
        raw_src, dst_qs, dst_scales, n_rows, n_blocks, dst_row_offset
    );
}

extern "C" void launch_repack_q6_k_raw_to_cuda(
    cudaStream_t stream,
    const uint8_t* raw_src,
    uint8_t* dst_ql,
    uint8_t* dst_qh,
    int8_t* dst_scales,
    __half* dst_d,
    uint32_t n_rows,
    uint32_t n_blocks
) {
    const uint32_t total = n_rows * n_blocks;
    if (total == 0) return;
    repack_q6_k_raw_to_cuda_kernel<<<total, 32, 0, stream>>>(
        raw_src, dst_ql, dst_qh, dst_scales, dst_d, n_rows, n_blocks
    );
}

extern "C" void launch_repack_q8_0_to_cuda_q4_0(
    cudaStream_t stream,
    const uint8_t* raw_q8,
    uint4* dst_qs,
    __half* dst_scales,
    uint32_t n_rows,
    uint32_t n_blocks
) {
    const uint32_t total = n_rows * n_blocks;
    if (total == 0) return;
    const int threads = 256;
    const int blocks = (total + threads - 1) / threads;
    repack_q8_0_to_cuda_q4_0_kernel<<<blocks, threads, 0, stream>>>(
        raw_q8, dst_qs, dst_scales, n_rows, n_blocks
    );
}

extern "C" void launch_repack_f32_to_f16(
    cudaStream_t stream,
    const float* src,
    __half* dst,
    uint32_t count
) {
    if (count == 0) return;
    const int threads = 256;
    const int blocks = (count + threads - 1) / threads;
    repack_f32_to_f16_kernel<<<blocks, threads, 0, stream>>>(src, dst, count);
}
