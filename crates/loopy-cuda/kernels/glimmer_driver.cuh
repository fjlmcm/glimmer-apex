// Portable runtime-loaded CUDA Driver API helpers via dlopen("libcuda.so.1").
// Keeps build.rs link flags 100% unchanged across systems without driver link stubs.
#pragma once

#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

#if defined(__linux__)
#include <dlfcn.h>
#endif

#if defined(__CUDACC__) && ((__CUDACC_VER_MAJOR__ > 11) || (__CUDACC_VER_MAJOR__ == 11 && __CUDACC_VER_MINOR__ >= 7))
#define GLM_GRID_CONSTANT __grid_constant__
#else
#define GLM_GRID_CONSTANT
#endif

// Exact 128-byte, 64-byte-aligned ABI match for CUtensorMap in <cuda.h>.
struct alignas(64) GlmCuTensorMap {
    uint64_t opaque[16];
};
static_assert(sizeof(GlmCuTensorMap) == 128, "GlmCuTensorMap must be 128 bytes");

struct GlmCuMemAllocationProp {
    int type;                 // CU_MEM_ALLOCATION_TYPE_PINNED = 1
    int requestedHandleTypes; // CU_MEM_HANDLE_TYPE_NONE = 0
    struct {
        int type;             // CU_MEM_LOCATION_TYPE_DEVICE = 1
        int id;               // device ordinal
    } location;
    void* win32SecurityAttributes;
    struct {
        unsigned char compressionType;
        unsigned char gpuDirectRDMACapable;
        unsigned short usage;
        unsigned char reserved[4];
    } allocFlags;
};

struct GlmCuMemAccessDesc {
    struct {
        int type; // CU_MEM_LOCATION_TYPE_DEVICE = 1
        int id;
    } location;
    int flags;    // CU_MEM_ACCESS_FLAGS_PROT_READWRITE = 3
};

struct GlmDriverApi {
    bool loaded = false;
    int (*cuTensorMapEncodeTiled)(
        GlmCuTensorMap* tensorMap,
        int tensorDataType,
        uint32_t tensorRank,
        void* globalAddress,
        const uint64_t* globalDim,
        const uint64_t* globalStrides,
        const uint32_t* boxDim,
        const uint32_t* elementStrides,
        int interleave,
        int swizzle,
        int l2Promotion,
        int oobFill
    ) = nullptr;

    int (*cuMemGetAllocationGranularity)(
        size_t* granularity,
        const GlmCuMemAllocationProp* prop,
        int option
    ) = nullptr;
    int (*cuMemAddressReserve)(
        unsigned long long* ptr,
        size_t size,
        size_t alignment,
        unsigned long long addr,
        unsigned long long flags
    ) = nullptr;
    int (*cuMemAddressFree)(unsigned long long ptr, size_t size) = nullptr;
    int (*cuMemCreate)(
        unsigned long long* handle,
        size_t size,
        const GlmCuMemAllocationProp* prop,
        unsigned long long flags
    ) = nullptr;
    int (*cuMemRelease)(unsigned long long handle) = nullptr;
    int (*cuMemMap)(
        unsigned long long ptr,
        size_t size,
        size_t offset,
        unsigned long long handle,
        unsigned long long flags
    ) = nullptr;
    int (*cuMemUnmap)(unsigned long long ptr, size_t size) = nullptr;
    int (*cuMemSetAccess)(
        unsigned long long ptr,
        size_t size,
        const GlmCuMemAccessDesc* desc,
        size_t count
    ) = nullptr;
};

inline const GlmDriverApi& glm_driver_api() {
    static const GlmDriverApi api = [] {
        GlmDriverApi a = {};
#if defined(__linux__)
        void* lib = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (lib == nullptr) {
            lib = dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
        }
        if (lib != nullptr) {
            a.loaded = true;
            a.cuTensorMapEncodeTiled = reinterpret_cast<decltype(a.cuTensorMapEncodeTiled)>(
                dlsym(lib, "cuTensorMapEncodeTiled"));
            a.cuMemGetAllocationGranularity = reinterpret_cast<decltype(a.cuMemGetAllocationGranularity)>(
                dlsym(lib, "cuMemGetAllocationGranularity"));
            a.cuMemAddressReserve = reinterpret_cast<decltype(a.cuMemAddressReserve)>(
                dlsym(lib, "cuMemAddressReserve"));
            a.cuMemAddressFree = reinterpret_cast<decltype(a.cuMemAddressFree)>(
                dlsym(lib, "cuMemAddressFree"));
            a.cuMemCreate = reinterpret_cast<decltype(a.cuMemCreate)>(
                dlsym(lib, "cuMemCreate"));
            a.cuMemRelease = reinterpret_cast<decltype(a.cuMemRelease)>(
                dlsym(lib, "cuMemRelease"));
            a.cuMemMap = reinterpret_cast<decltype(a.cuMemMap)>(
                dlsym(lib, "cuMemMap"));
            a.cuMemUnmap = reinterpret_cast<decltype(a.cuMemUnmap)>(
                dlsym(lib, "cuMemUnmap"));
            a.cuMemSetAccess = reinterpret_cast<decltype(a.cuMemSetAccess)>(
                dlsym(lib, "cuMemSetAccess"));
        }
#endif
        return a;
    }();
    return api;
}

// Encodes a 2D UINT8 TMA tile map over `total_tiles` contiguous 2,368-byte (`37 x 64 B`) NVFP4 tiles.
// Each TMA load `{0, tile_idx * 37}` transfers `64 x 37 = 2,368` bytes into a 128-byte-aligned SMEM slot.
inline bool glm_encode_nvfp4_tma_map(
    GlmCuTensorMap* out_map, const void* tiles_ptr, uint64_t total_tiles
) {
    const GlmDriverApi& api = glm_driver_api();
    if (out_map == nullptr || tiles_ptr == nullptr || total_tiles == 0ull
        || api.cuTensorMapEncodeTiled == nullptr) {
        return false;
    }
    const uint64_t global_dim[2] = {64ull, total_tiles * 37ull};
    const uint64_t global_strides[1] = {64ull};
    const uint32_t box_dim[2] = {64u, 37u};
    const uint32_t elem_strides[2] = {1u, 1u};
    // dataType = 0 (UINT8), interleave = 0 (NONE), swizzle = 0 (NONE), l2Promotion = 2 (128B), oobFill = 0
    const int rc = api.cuTensorMapEncodeTiled(
        out_map,
        0,
        2u,
        const_cast<void*>(tiles_ptr),
        global_dim,
        global_strides,
        box_dim,
        elem_strides,
        0,
        0,
        2,
        0);
    return rc == 0;
}
