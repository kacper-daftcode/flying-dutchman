#include <cuda_fp16.h>
#include <cuda.h>
#include "exl3_decode_wave_x4.cuh"

#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <cstdlib>
#include <string>
#include <dlfcn.h>
#include "../util.h"
#include "../util.cuh"
#include "hadamard_inner.cuh"
#include "exl3_moe_common.cuh"

// ---------------------------------------------------------------------------
// Prefill-native m16x4 (tor D): expert-major groups of 6 experts x 64 rows
// through the x4 canon pair. Stage kernels write the rotated ABIs the canons
// expect (ABI-ROT: per-slab slice rotation on the up side, slice-pair swap
// on the down side — the rotation lives in the LAYOUT because LDGSTS has no
// UR addend on the gmem side; DESIGN 5v''). Empty rows (row_map -1) are
// staged as zeros — the canon output rows are then exactly zero (degenerate
// class validated on silicon) and the scatter skips them.
//
// Driver API via dlopen (house pattern, see exl3_decode_wave_m8.cu).

static CUresult (*px4_cuModuleLoad)(CUmodule*, const char*) = nullptr;
static CUresult (*px4_cuModuleGetFunction)(CUfunction*, CUmodule,
                                           const char*) = nullptr;
static CUresult (*px4_cuLaunchKernel)(CUfunction, unsigned, unsigned,
                                      unsigned, unsigned, unsigned, unsigned,
                                      unsigned, CUstream, void**,
                                      void**) = nullptr;
static CUresult (*px4_cuGetErrorString)(CUresult, const char**) = nullptr;

static bool x4_drv_open()
{
    void* h = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
    if (!h) return false;
    px4_cuModuleLoad = (decltype(px4_cuModuleLoad)) dlsym(h, "cuModuleLoad");
    px4_cuModuleGetFunction =
        (decltype(px4_cuModuleGetFunction)) dlsym(h, "cuModuleGetFunction");
    px4_cuLaunchKernel =
        (decltype(px4_cuLaunchKernel)) dlsym(h, "cuLaunchKernel");
    px4_cuGetErrorString =
        (decltype(px4_cuGetErrorString)) dlsym(h, "cuGetErrorString");
    return px4_cuModuleLoad && px4_cuModuleGetFunction && px4_cuLaunchKernel
        && px4_cuGetErrorString;
}

static CUfunction x4_fns[2] = {};      // [uni_m16x4d, k1_m16x4]
static int x4_state = -1;
static bool x4_drv_ready = false;

static void drv_check_x4(CUresult r, const char* what)
{
    if (r != CUDA_SUCCESS)
    {
        const char* s = nullptr;
        if (px4_cuGetErrorString) px4_cuGetErrorString(r, &s);
        TORCH_CHECK(false, "decode wave x4 driver API: ", what, ": ",
                    s ? s : "?");
    }
}

static bool x4_try_load()
{
    const char* dir = std::getenv("VLLM_MOE_W2_EXL3_WAVE_M8_CUBIN_DIR");
    if (!dir || !dir[0]) return false;
    if (!x4_drv_ready) x4_drv_ready = x4_drv_open();
    if (!x4_drv_ready) return false;
    cudaFree(nullptr);
    static const char* const files[2] = {
        "uni_m16x4d_k6144.cubin", "k1_m16x4_n6144.cubin" };
    static const char* const entries[2] = {
        "exl3_wave_uni_k2cb0", "exl3_wave_k1cb0" };
    for (int i = 0; i < 2; ++i)
    {
        const std::string path = std::string(dir) + "/" + files[i];
        CUmodule mod = nullptr;
        if (px4_cuModuleLoad(&mod, path.c_str()) != CUDA_SUCCESS)
            return false;
        if (px4_cuModuleGetFunction(&x4_fns[i], mod, entries[i])
            != CUDA_SUCCESS)
            return false;
    }
    return true;
}

bool exl3_wave_x4_available(int64_t size_h)
{
    if (size_h != 6144) return false;   // rodzina GLM base-only
    if (x4_state < 0) x4_state = x4_try_load() ? 1 : 0;
    return x4_state == 1;
}

// ---------------------------------------------------------------------------
// Rotated 128-chunk pair store: rows {r8, r8+8} of one slab into the x4
// A-frag layout ([slice][lane 32][8 halves], 16 B per (slice, lane)).
// Lane l = sl*4+cq issues exactly one uint4. rot_kind 0 = uni (mod-4
// rotation within slice quads), 1 = k1 (pair swap by slab>>1).

static __device__ __forceinline__ void x4_store_pairs
(
    half* __restrict__ dst, const int c128, const int r8,
    const half* __restrict__ s0, const half* __restrict__ s1,
    const int rot_kind, const int slab
)
{
    const int lane = threadIdx.x % 32;
    const int sl = lane >> 2;
    const int cq = lane & 3;
    const int S = c128 * 8 + sl;
    int dstS;
    if (rot_kind == 0)
        dstS = ((S >> 2) << 2) | (((S & 3) - slab) & 3);
    else
        dstS = ((S >> 1) << 1) | ((S & 1) ^ (slab >> 1));
    const uint32_t* q0 = (const uint32_t*) s0;
    const uint32_t* q1 = (const uint32_t*) s1;
    uint4 v;
    v.x = q0[sl * 8 + cq];
    v.y = q1[sl * 8 + cq];
    v.z = q0[sl * 8 + cq + 4];
    v.w = q1[sl * 8 + cq + 4];
    ((uint4*) (dst + ((size_t) dstS * 32 + (r8 * 4 + cq)) * 8))[0] = v;
}

// ---------------------------------------------------------------------------
// Stage 1: gather + input hadamard (suh) -> a16x4 (ABI-ROT, up side).

__global__ __launch_bounds__(128)
static void decode_wave_x4_stage_in_kernel
(
    const half* __restrict__ xs,              // (T, H)
    const int* __restrict__ row_map,          // (6, 64)
    const uintptr_t* __restrict__ suh_ptrs,   // (12,)
    half* __restrict__ a16x4,
    const int size_k
)
{
    __shared__ half sm[4 * 2 * 128];
    const int chunks = size_k / 128;
    const int total = 12 * 4 * 8 * chunks;
    const int warps_grid = gridDim.x * blockDim.x / 32;
    const int wid = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    half* s0 = sm + wid * 256;
    half* s1 = s0 + 128;
    int task = blockIdx.x * (blockDim.x / 32) + wid;
    for (; task < total; task += warps_grid)
    {
        const int slot = task / (4 * 8 * chunks);
        int rem = task % (4 * 8 * chunks);
        const int slab = rem / (8 * chunks);
        rem %= 8 * chunks;
        const int r8 = rem / chunks;
        const int c128 = rem % chunks;
        const int off = c128 * 128;
        const int e = slot >> 1;
        const int tok_lo = row_map[e * 64 + slab * 16 + r8];
        const int tok_hi = row_map[e * 64 + slab * 16 + r8 + 8];
        const half* suh = (const half*) suh_ptrs[slot];
        if (tok_lo >= 0)
            had_hf_r_128_inner<true, false>
                (xs + (size_t) tok_lo * size_k + off, s0, suh + off,
                 0.088388347648f);
        else
        {
            ((uint32_t*) s0)[lane] = 0u;
            ((uint32_t*) s0)[lane + 32] = 0u;
        }
        if (tok_hi >= 0)
            had_hf_r_128_inner<true, false>
                (xs + (size_t) tok_hi * size_k + off, s1, suh + off,
                 0.088388347648f);
        else
        {
            ((uint32_t*) s1)[lane] = 0u;
            ((uint32_t*) s1)[lane + 32] = 0u;
        }
        __syncwarp();
        x4_store_pairs(a16x4 + ((size_t) slot * 4 + slab) * 384 * 256,
                       c128, r8, s0, s1, 0, slab);
    }
}

// ---------------------------------------------------------------------------
// Stage 3: silu(g)*u + down input hadamard (suh_w2) -> di16x4 (ABI-ROT-k1).
// Base-only single-plan inner; empty rows carry zero c_up and stay zero.

__global__ __launch_bounds__(128)
static void decode_wave_x4_act_stage_kernel
(
    const half* __restrict__ c_up,            // (12, 64, I) flat
    half* __restrict__ di16x4,
    const uintptr_t* __restrict__ up_svh,     // (12,)
    const uintptr_t* __restrict__ dn_suh,     // (6,)
    const int size_i,
    const float act_limit
)
{
    __shared__ half sm[4 * 2 * 128];
    const int chunks = size_i / 128;
    const int total = 6 * 4 * 8 * chunks;
    const int warps_grid = gridDim.x * blockDim.x / 32;
    const int wid = threadIdx.x / 32;
    half* s0 = sm + wid * 256;
    half* s1 = s0 + 128;
    int task = blockIdx.x * (blockDim.x / 32) + wid;
    for (; task < total; task += warps_grid)
    {
        const int e = task / (4 * 8 * chunks);
        int rem = task % (4 * 8 * chunks);
        const int slab = rem / (8 * chunks);
        rem %= 8 * chunks;
        const int r8 = rem / chunks;
        const int c128 = rem % chunks;
        const int off = c128 * 128;
        const size_t rw = (size_t) size_i;
        const half* svh_g = ((const half*) up_svh[2 * e]) + off;
        const half* svh_u = ((const half*) up_svh[2 * e + 1]) + off;
        const half* suh_d = ((const half*) dn_suh[e]) + off;
        #pragma unroll
        for (int hh = 0; hh < 2; ++hh)
        {
            const int m = slab * 16 + r8 + 8 * hh;
            had_hf_r_128_guad_inner
            (
                c_up + ((size_t) (2 * e) * 64 + m) * rw + off,
                c_up + ((size_t) (2 * e + 1) * 64 + m) * rw + off,
                hh ? s1 : s0,
                svh_g, svh_u, suh_d,
                0.088388347648f, act_limit, MOE_ACT_SILU
            );
        }
        __syncwarp();
        x4_store_pairs(di16x4 + ((size_t) e * 4 + slab) * 128 * 256,
                       c128, r8, s0, s1, 1, slab);
    }
}

// ---------------------------------------------------------------------------
// Stage 5: down output hadamard (svh_w2) * routing weight + atomic scatter.

__global__ __launch_bounds__(512)
static void decode_wave_x4_out_kernel
(
    const half* __restrict__ c_down,          // (6, 64, H) flat
    float* __restrict__ out,
    const int* __restrict__ row_map,
    const half* __restrict__ row_w,
    const uintptr_t* __restrict__ dn_svh,
    const int size_h
)
{
    const int chunks = size_h / 128;
    const int total = 6 * 64 * chunks;
    const int warps_grid = gridDim.x * blockDim.x / 32;
    int task = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    for (; task < total; task += warps_grid)
    {
        const int e = task / (64 * chunks);
        const int rem = task % (64 * chunks);
        const int row = rem / chunks;
        const int off = (rem % chunks) * 128;
        const int tok = row_map[e * 64 + row];
        if (tok < 0) continue;
        had_hf_r_128_d_inner
        (
            c_down + ((size_t) e * 64 + row) * size_h + off,
            out + (size_t) tok * size_h + off,
            ((const half*) dn_svh[e]) + off,
            0.088388347648f * __half2float(row_w[e * 64 + row])
        );
    }
}

// ---------------------------------------------------------------------------

static void x4_group_run
(
    cudaStream_t stream, const CUfunction* fns,
    const half* x, float* out,
    const int* rmap, const half* rw,
    const at::Tensor& up_tr, const uintptr_t* p_up_suh,
    const uintptr_t* p_up_svh,
    const at::Tensor& dn_tr, const uintptr_t* p_dn_suh,
    const uintptr_t* p_dn_svh,
    half* p_a, half* p_cu, half* p_di, half* p_cd,
    const int H, const int I, const float act_limit
)
{
    {
        const int tasks = 12 * 4 * 8 * (H / 128);
        decode_wave_x4_stage_in_kernel
            <<<CEIL_DIVIDE(tasks, 4), 128, 0, stream>>>
            (x, rmap, p_up_suh, p_a, H);
    }
    {
        void* p_tr = (void*) up_tr.data_ptr();
        void* args[] = { &p_tr, &p_a, &p_cu };
        drv_check_x4(px4_cuLaunchKernel(fns[0], 768, 1, 1, 512, 1, 1, 0,
                                        (CUstream) stream, args, nullptr),
                     "uni_m16x4");
    }
    {
        const int tasks = 6 * 4 * 8 * (I / 128);
        decode_wave_x4_act_stage_kernel
            <<<CEIL_DIVIDE(tasks, 4), 128, 0, stream>>>
            (p_cu, p_di, p_up_svh, p_dn_suh, I, act_limit);
    }
    {
        void* p_tr = (void*) dn_tr.data_ptr();
        void* args[] = { &p_tr, &p_di, &p_cd };
        drv_check_x4(px4_cuLaunchKernel(fns[1], 1152, 1, 1, 512, 1, 1, 0,
                                        (CUstream) stream, args, nullptr),
                     "k1_m16x4");
    }
    {
        const int tasks = 6 * 64 * (H / 128);
        const int smem = 4 * 128 * sizeof(float);
        decode_wave_x4_out_kernel
            <<<CEIL_DIVIDE(tasks, 4), 128, smem, stream>>>
            (p_cd, out, rmap, rw, p_dn_svh, H);
    }
}

void exl3_decode_wave_x4_layer
(
    const at::Tensor& hidden_state,
    const at::Tensor& output_state,
    const at::Tensor& row_map,
    const at::Tensor& row_weights,
    const at::Tensor& up_tr_g,
    const at::Tensor& up_suh_g,
    const at::Tensor& up_svh_g,
    const at::Tensor& dn_tr_g,
    const at::Tensor& dn_suh_g,
    const at::Tensor& dn_svh_g,
    const at::Tensor& a16x4,
    const at::Tensor& c_up,
    const at::Tensor& di16x4,
    const at::Tensor& c_down,
    const double act_limit
)
{
    const at::cuda::OptionalCUDAGuard device_guard(hidden_state.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(hidden_state, kHalf);
    TORCH_CHECK_DIM(hidden_state, 2);
    const int H = (int) hidden_state.size(1);
    const int I = (int) c_up.size(2);
    TORCH_CHECK(H == 6144 && I == 2048,
                "decode wave x4: GLM base-only (H=6144, I=2048)");
    TORCH_CHECK(exl3_wave_x4_available(H),
                "decode wave x4: cubin set unavailable "
                "(VLLM_MOE_W2_EXL3_WAVE_M8_CUBIN_DIR)");
    const int64_t G = up_tr_g.size(0);
    TORCH_CHECK(row_map.dtype() == at::kInt && row_map.size(0) == 6 * G
                && row_map.size(1) == 64, "row_map (6G,64) int32");
    TORCH_CHECK_DTYPE(row_weights, kHalf);
    TORCH_CHECK_DTYPE(output_state, kFloat);
    TORCH_CHECK(output_state.size(1) == H, "output width");
    TORCH_CHECK(up_tr_g.size(1) == 12 && dn_tr_g.size(1) == 6, "tables");
    TORCH_CHECK(a16x4.numel() == 12 * 4 * 384 * 256, "a16x4 scratch");
    TORCH_CHECK(c_up.numel() == (int64_t) 12 * 64 * I, "c_up scratch");
    TORCH_CHECK(di16x4.numel() == 6 * 4 * 128 * 256, "di16x4 scratch");
    TORCH_CHECK(c_down.numel() == (int64_t) 6 * 64 * H, "c_down scratch");

    const half* x = (const half*) hidden_state.data_ptr();
    float* out = (float*) output_state.data_ptr();
    const int* rmap0 = (const int*) row_map.data_ptr();
    const half* rw0 = (const half*) row_weights.data_ptr();
    const uintptr_t* up_suh0 = (const uintptr_t*) up_suh_g.data_ptr();
    const uintptr_t* up_svh0 = (const uintptr_t*) up_svh_g.data_ptr();
    const uintptr_t* dn_suh0 = (const uintptr_t*) dn_suh_g.data_ptr();
    const uintptr_t* dn_svh0 = (const uintptr_t*) dn_svh_g.data_ptr();
    half* p_a = (half*) a16x4.data_ptr();
    half* p_cu = (half*) c_up.data_ptr();
    half* p_di = (half*) di16x4.data_ptr();
    half* p_cd = (half*) c_down.data_ptr();

    for (int64_t g = 0; g < G; ++g)
    {
        x4_group_run(stream, x4_fns, x, out,
                     rmap0 + g * 6 * 64, rw0 + g * 6 * 64,
                     up_tr_g[g], up_suh0 + g * 12, up_svh0 + g * 12,
                     dn_tr_g[g], dn_suh0 + g * 6, dn_svh0 + g * 6,
                     p_a, p_cu, p_di, p_cd, H, I, (float) act_limit);
    }
    cuda_check(cudaPeekAtLastError());
}

// ---------------------------------------------------------------------------
// MUL1 (cb2) base-only x4 route, K per layer (additive; the 3INST route
// above is unchanged). Same stage kernels, same rotated ABIs, same group
// of 6 experts x 64 rows; only the canon pair differs:
//   uk{K}_m16x4_k6144.cubin (exl3_wave_uk{K}cb2) + dk{K}_m16x4_n6144.cubin
//   (exl3_wave_dk{K}cb2), from VLLM_MOE_W2_EXL3_WAVE_WIDE_CUBIN_DIR
//   (fallback VLLM_MOE_W2_EXL3_WAVE_M8_CUBIN_DIR). K = bits in 3..6.

static CUfunction x4k_fns[4][2] = {};
static int x4k_state[4] = { -1, -1, -1, -1 };

static bool x4k_try_load(int bits)
{
    const char* dir = std::getenv("VLLM_MOE_W2_EXL3_WAVE_WIDE_CUBIN_DIR");
    if (!dir || !dir[0]) dir = std::getenv("VLLM_MOE_W2_EXL3_WAVE_M8_CUBIN_DIR");
    if (!dir || !dir[0]) return false;
    if (!x4_drv_ready) x4_drv_ready = x4_drv_open();
    if (!x4_drv_ready) return false;
    cudaFree(nullptr);
    const std::string k = std::to_string(bits);
    const std::string files[2] = {
        "uk" + k + "_m16x4_k6144.cubin", "dk" + k + "_m16x4_n6144.cubin" };
    const std::string entries[2] = {
        "exl3_wave_uk" + k + "cb2", "exl3_wave_dk" + k + "cb2" };
    for (int i = 0; i < 2; ++i)
    {
        const std::string path = std::string(dir) + "/" + files[i];
        CUmodule mod = nullptr;
        if (px4_cuModuleLoad(&mod, path.c_str()) != CUDA_SUCCESS)
            return false;
        if (px4_cuModuleGetFunction(&x4k_fns[bits - 3][i], mod,
                                    entries[i].c_str()) != CUDA_SUCCESS)
            return false;
    }
    return true;
}

bool exl3_wave_x4_mul1_available(int64_t bits, int64_t size_h)
{
    if (size_h != 6144 || bits < 3 || bits > 6) return false;
    const int b = (int) bits - 3;
    if (x4k_state[b] < 0) x4k_state[b] = x4k_try_load((int) bits) ? 1 : 0;
    return x4k_state[b] == 1;
}

void exl3_decode_wave_x4_layer_mul1
(
    const at::Tensor& hidden_state,
    const at::Tensor& output_state,
    const at::Tensor& row_map,
    const at::Tensor& row_weights,
    const at::Tensor& up_tr_g,
    const at::Tensor& up_suh_g,
    const at::Tensor& up_svh_g,
    const at::Tensor& dn_tr_g,
    const at::Tensor& dn_suh_g,
    const at::Tensor& dn_svh_g,
    const at::Tensor& a16x4,
    const at::Tensor& c_up,
    const at::Tensor& di16x4,
    const at::Tensor& c_down,
    const double act_limit,
    const int64_t bits
)
{
    const at::cuda::OptionalCUDAGuard device_guard(hidden_state.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(hidden_state, kHalf);
    TORCH_CHECK_DIM(hidden_state, 2);
    const int H = (int) hidden_state.size(1);
    const int I = (int) c_up.size(2);
    TORCH_CHECK(H == 6144 && I == 2048,
                "decode wave x4 mul1: whole experts (H=6144, I=2048)");
    TORCH_CHECK(exl3_wave_x4_mul1_available(bits, H),
                "decode wave x4 mul1: no canon pair for K=", bits,
                " (VLLM_MOE_W2_EXL3_WAVE_WIDE_CUBIN_DIR)");
    const int64_t G = up_tr_g.size(0);
    TORCH_CHECK(row_map.dtype() == at::kInt && row_map.size(0) == 6 * G
                && row_map.size(1) == 64, "row_map (6G,64) int32");
    TORCH_CHECK_DTYPE(row_weights, kHalf);
    TORCH_CHECK_DTYPE(output_state, kFloat);
    TORCH_CHECK(output_state.size(1) == H, "output width");
    TORCH_CHECK(up_tr_g.size(1) == 12 && dn_tr_g.size(1) == 6, "tables");
    TORCH_CHECK(a16x4.numel() == 12 * 4 * 384 * 256, "a16x4 scratch");
    TORCH_CHECK(c_up.numel() == (int64_t) 12 * 64 * I, "c_up scratch");
    TORCH_CHECK(di16x4.numel() == 6 * 4 * 128 * 256, "di16x4 scratch");
    TORCH_CHECK(c_down.numel() == (int64_t) 6 * 64 * H, "c_down scratch");

    const half* x = (const half*) hidden_state.data_ptr();
    float* out = (float*) output_state.data_ptr();
    const int* rmap0 = (const int*) row_map.data_ptr();
    const half* rw0 = (const half*) row_weights.data_ptr();
    const uintptr_t* up_suh0 = (const uintptr_t*) up_suh_g.data_ptr();
    const uintptr_t* up_svh0 = (const uintptr_t*) up_svh_g.data_ptr();
    const uintptr_t* dn_suh0 = (const uintptr_t*) dn_suh_g.data_ptr();
    const uintptr_t* dn_svh0 = (const uintptr_t*) dn_svh_g.data_ptr();
    half* p_a = (half*) a16x4.data_ptr();
    half* p_cu = (half*) c_up.data_ptr();
    half* p_di = (half*) di16x4.data_ptr();
    half* p_cd = (half*) c_down.data_ptr();
    const CUfunction* fns = x4k_fns[bits - 3];

    for (int64_t g = 0; g < G; ++g)
    {
        x4_group_run(stream, fns, x, out,
                     rmap0 + g * 6 * 64, rw0 + g * 6 * 64,
                     up_tr_g[g], up_suh0 + g * 12, up_svh0 + g * 12,
                     dn_tr_g[g], dn_suh0 + g * 6, dn_svh0 + g * 6,
                     p_a, p_cu, p_di, p_cd, H, I, (float) act_limit);
    }
    cuda_check(cudaPeekAtLastError());
}
