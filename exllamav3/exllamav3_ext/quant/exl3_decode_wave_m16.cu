#include <cuda_fp16.h>
#include <cuda.h>
#include "exl3_decode_wave_m16.cuh"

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
// Driver API via dlopen (house pattern, see exl3_decode_wave_m8.cu).

static CUresult (*p16_cuModuleLoad)(CUmodule*, const char*) = nullptr;
static CUresult (*p16_cuModuleGetFunction)(CUfunction*, CUmodule,
                                           const char*) = nullptr;
static CUresult (*p16_cuLaunchKernel)(CUfunction, unsigned, unsigned,
                                      unsigned, unsigned, unsigned, unsigned,
                                      unsigned, CUstream, void**,
                                      void**) = nullptr;
static CUresult (*p16_cuGetErrorString)(CUresult, const char**) = nullptr;

static bool m16_drv_open()
{
    void* h = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
    if (!h) return false;
    p16_cuModuleLoad = (decltype(p16_cuModuleLoad)) dlsym(h, "cuModuleLoad");
    p16_cuModuleGetFunction =
        (decltype(p16_cuModuleGetFunction)) dlsym(h, "cuModuleGetFunction");
    p16_cuLaunchKernel =
        (decltype(p16_cuLaunchKernel)) dlsym(h, "cuLaunchKernel");
    p16_cuGetErrorString =
        (decltype(p16_cuGetErrorString)) dlsym(h, "cuGetErrorString");
    return p16_cuModuleLoad && p16_cuModuleGetFunction && p16_cuLaunchKernel
        && p16_cuGetErrorString;
}

// ---------------------------------------------------------------------------
// m16 cubin loader (lazy, cached verdict; degradation contract as m8).
// GLM base-only: [uni_m16_k6144, k1_m16_n6144] (guarded set preferred —
// REQUIRED by the in-graph route: fixed group count, empty groups exit
// in the canon prologue).

static CUfunction m16_fns[2] = {};     // [uni, k1]
static int m16_state = -1;             // -1 unknown, 0 unavailable, 1 loaded
static bool m16_is_guarded = false;
static bool m16_drv_ready = false;

static void drv_check16(CUresult r, const char* what)
{
    if (r != CUDA_SUCCESS)
    {
        const char* s = nullptr;
        if (p16_cuGetErrorString) p16_cuGetErrorString(r, &s);
        TORCH_CHECK(false, "decode wave m16 driver API: ", what, ": ",
                    s ? s : "?");
    }
}

static bool m16_try_load_set(const char* dir, const char* const files[2])
{
    static const char* const entries[2] = {
        "exl3_wave_uni_k2cb0", "exl3_wave_k1cb0" };
    for (int i = 0; i < 2; ++i)
    {
        const std::string path = std::string(dir) + "/" + files[i];
        CUmodule mod = nullptr;
        if (p16_cuModuleLoad(&mod, path.c_str()) != CUDA_SUCCESS)
            return false;
        if (p16_cuModuleGetFunction(&m16_fns[i], mod, entries[i])
            != CUDA_SUCCESS)
            return false;
    }
    return true;
}

static bool m16_try_load()
{
    const char* dir = std::getenv("VLLM_MOE_W2_EXL3_WAVE_M8_CUBIN_DIR");
    if (!dir || !dir[0]) return false;
    if (!m16_drv_ready) m16_drv_ready = m16_drv_open();
    if (!m16_drv_ready) return false;
    cudaFree(nullptr);
    static const char* const guarded[2] = {
        "uni_m16g_k6144.cubin", "k1_m16g_n6144.cubin" };
    static const char* const plain[2] = {
        "uni_m16_k6144.cubin", "k1_m16_n6144.cubin" };
    if (m16_try_load_set(dir, guarded))
    { m16_is_guarded = true; return true; }
    m16_is_guarded = false;
    return m16_try_load_set(dir, plain);
}

bool exl3_wave_m16_available(int64_t size_h)
{
    if (size_h != 6144) return false;   // m16 = rodzina GLM ([O] F-C0)
    if (m16_state < 0) m16_state = m16_try_load() ? 1 : 0;
    return m16_state == 1;
}

bool exl3_wave_m16_guarded(int64_t size_h)
{
    return exl3_wave_m16_available(size_h) && m16_is_guarded;
}

// ---------------------------------------------------------------------------
// Interleaved pair store: rows {r, r+8} of one 128-half chunk from smem
// scratch into d_a16[slot][r%8][k/2][r/8][k%2] (half offset: slot*16K +
// r*2K + off*2 + p*4; DESIGN 5u).

static __device__ __forceinline__ void m16_store_pairs_il
(
    half* __restrict__ dst16, const size_t slot, const int r,
    const int off, const int size_k,
    const half* __restrict__ s0, const half* __restrict__ s1
)
{
    const int lane = threadIdx.x % 32;
    uint2* dst = (uint2*)
        (dst16 + slot * 16 * (size_t) size_k + (size_t) r * 2 * size_k
         + (size_t) off * 2);
    const uint32_t* q0 = (const uint32_t*) s0;
    const uint32_t* q1 = (const uint32_t*) s1;
    #pragma unroll
    for (int p = lane; p < 64; p += 32)
    {
        uint2 v;
        v.x = q0[p];
        v.y = q1[p];
        dst[p] = v;
    }
}

// ---------------------------------------------------------------------------
// Stage 1: per (slot, row-pair) input hadamard -> INTERLEAVED a_had16.
// Empty rows are written as zeros (work buffers never need re-zeroing
// between groups/layers); with the guarded canon set fully-empty
// experts are skipped entirely (their slots are never read).

__global__ __launch_bounds__(128)
static void decode_wave_m16_stage_in_kernel
(
    const half* __restrict__ xs,              // (T, K)
    const int* __restrict__ row_map,          // (6, 16)
    const uintptr_t* __restrict__ suh_ptrs,   // (2*na,)
    half* __restrict__ a_had16,               // (2*na, 16, K) INTERLEAVED
    const int n_slots,                        // 2*na
    const int num_active,                     // 6
    const int size_k,
    const int guarded
)
{
    __shared__ half sm[4 * 2 * 128];
    const int chunks = size_k / 128;
    const int total = n_slots * 8 * chunks;   // taski = pary wierszy
    const int warps_grid = gridDim.x * blockDim.x / 32;
    const int wid = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    half* s0 = sm + wid * 256;
    half* s1 = s0 + 128;
    int task = blockIdx.x * (blockDim.x / 32) + wid;
    for (; task < total; task += warps_grid)
    {
        const int slot = task / (8 * chunks);
        const int rem = task % (8 * chunks);
        const int r = rem / chunks;
        const int off = (rem % chunks) * 128;
        const int e = slot % num_active;
        if (guarded && row_map[e * 16] < 0) continue;
        const int tok_lo = row_map[e * 16 + r];
        const int tok_hi = row_map[e * 16 + r + 8];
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
        m16_store_pairs_il(a_had16, (size_t) slot, r, off, size_k, s0, s1);
    }
}

// ---------------------------------------------------------------------------
// Stage 3: activation + down staging -> INTERLEAVED d_in16. Empty rows
// carry zero c_up inputs and produce zero d_in rows (silu(0)*0 == 0);
// the dual inner's delta output goes to an smem trash slot (base-only:
// no dn3 stream exists for m16).

__global__ __launch_bounds__(128)
static void decode_wave_m16_act_stage_kernel
(
    const half* __restrict__ c_up_raw,        // (4*na, 16, I) flat
    half* __restrict__ d_in16,                // (2*na, 16, I) INTERLEAVED
    const uintptr_t* __restrict__ up_svh_ptrs,
    const uintptr_t* __restrict__ down_suh_ptrs,
    const int num_active,
    const int size_i,
    const float act_limit,
    const int* __restrict__ row_map,          // (6, 16)
    const int guarded
)
{
    __shared__ half sm[4 * 3 * 128];
    const int chunks = size_i / 128;
    const int total = num_active * 8 * chunks;
    const int warps_grid = gridDim.x * blockDim.x / 32;
    const int wid = threadIdx.x / 32;
    half* s0 = sm + wid * 384;
    half* s1 = s0 + 128;
    half* st = s0 + 256;
    int task = blockIdx.x * (blockDim.x / 32) + wid;
    for (; task < total; task += warps_grid)
    {
        const int e = task / (8 * chunks);
        if (guarded && row_map[e * 16] < 0) continue;
        const int rem = task % (8 * chunks);
        const int r = rem / chunks;
        const int off = (rem % chunks) * 128;
        const size_t rw = (size_t) size_i;
        #pragma unroll
        for (int h = 0; h < 2; ++h)
        {
            const int m = r + 8 * h;
            half* sd = h ? s1 : s0;
            had_hf_r_128_guad_dual_inner
            (
                c_up_raw + (((size_t) (0 * num_active + e)) * 16 + m) * rw + off,
                c_up_raw + (((size_t) (1 * num_active + e)) * 16 + m) * rw + off,
                c_up_raw + (((size_t) (2 * num_active + e)) * 16 + m) * rw + off,
                c_up_raw + (((size_t) (3 * num_active + e)) * 16 + m) * rw + off,
                sd,
                st,
                ((const half*) up_svh_ptrs[0 * num_active + e]) + off,
                ((const half*) up_svh_ptrs[1 * num_active + e]) + off,
                ((const half*) up_svh_ptrs[2 * num_active + e]) + off,
                ((const half*) up_svh_ptrs[3 * num_active + e]) + off,
                ((const half*) down_suh_ptrs[0 * num_active + e]) + off,
                ((const half*) down_suh_ptrs[1 * num_active + e]) + off,
                0.088388347648f,
                act_limit,
                MOE_ACT_SILU
            );
        }
        __syncwarp();
        m16_store_pairs_il(d_in16, (size_t) e, r, off, size_i, s0, s1);
    }
}

// ---------------------------------------------------------------------------
// Stage 5: down output hadamard + routing weight + atomic scatter (flat
// c_down, 16 rows; empty rows skipped — weight 0 anyway).

__global__ __launch_bounds__(512)
static void decode_wave_m16_out_kernel
(
    const half* __restrict__ c_down_raw,      // (2*na, 16, H) flat
    float* __restrict__ output_state,         // (T, H)
    const int* __restrict__ row_map,          // (6, 16)
    const half* __restrict__ row_weights,     // (6, 16)
    const uintptr_t* __restrict__ down_svh_ptrs,
    const int num_active,
    const int size_h
)
{
    const int chunks = size_h / 128;
    const int total = num_active * 16 * chunks;
    const int warps_grid = gridDim.x * blockDim.x / 32;
    int task = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    for (; task < total; task += warps_grid)
    {
        const int e = task / (16 * chunks);
        const int rem = task % (16 * chunks);
        const int row = rem / chunks;
        const int off = (rem % chunks) * 128;
        const int tok = row_map[e * 16 + row];
        if (tok < 0) continue;
        const size_t r = (size_t) size_h;
        had_hf_r_128_d_dual_inner
        (
            c_down_raw + (((size_t) (0 * num_active + e)) * 16 + row) * r + off,
            c_down_raw + (((size_t) (1 * num_active + e)) * 16 + row) * r + off,
            output_state + (size_t) tok * size_h + off,
            ((const half*) down_svh_ptrs[0 * num_active + e]) + off,
            ((const half*) down_svh_ptrs[1 * num_active + e]) + off,
            0.088388347648f * __half2float(row_weights[e * 16 + row])
        );
    }
}

// ---------------------------------------------------------------------------

void exl3_decode_wave_dual_m16
(
    const at::Tensor& hidden_state,
    const at::Tensor& output_state,
    const at::Tensor& row_map,
    const at::Tensor& row_weights,

    const at::Tensor& up_trellis_ptrs,
    const at::Tensor& up_suh_ptrs,
    const at::Tensor& up_svh_ptrs,
    const at::Tensor& down_trellis_ptrs,
    const at::Tensor& down_suh_ptrs,
    const at::Tensor& down_svh_ptrs,

    const at::Tensor& a_had16,
    const at::Tensor& c_up_raw,
    const at::Tensor& d_in16,
    const at::Tensor& c_down_raw,

    const float act_limit,
    const int num_active
)
{
    const at::cuda::OptionalCUDAGuard device_guard(hidden_state.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const int na = num_active;
    TORCH_CHECK_DTYPE(hidden_state, kHalf);
    TORCH_CHECK_DIM(hidden_state, 2);
    const int size_h = (int) hidden_state.size(1);
    const int size_i = (int) c_up_raw.size(2);
    TORCH_CHECK(na == 6 && size_h == 6144 && size_i == 2048,
                "decode wave m16: na=6, H=6144 (GLM base-only), I=2048");
    TORCH_CHECK(exl3_wave_m16_available(size_h),
                "decode wave m16: cubin set unavailable "
                "(VLLM_MOE_W2_EXL3_WAVE_M8_CUBIN_DIR)");
    const int dn_grid = 6 * (size_h / 32);   // 1152 @6144
    TORCH_CHECK_DTYPE(output_state, kFloat);
    TORCH_CHECK(output_state.size(1) == size_h, "output width");
    TORCH_CHECK(row_map.dtype() == at::kInt &&
                row_map.size(0) == na && row_map.size(1) == 16,
                "row_map (6,16) int32");
    TORCH_CHECK_DTYPE(row_weights, kHalf);
    TORCH_CHECK(row_weights.size(0) == na && row_weights.size(1) == 16,
                "row_weights (6,16)");
    TORCH_CHECK(a_had16.size(0) == 2 * na && a_had16.size(1) == 16 &&
                a_had16.size(2) == size_h, "a_had16 (2na,16,H)");
    TORCH_CHECK(c_up_raw.size(0) == 4 * na && c_up_raw.size(1) == 16,
                "c_up (4na,16,I)");
    TORCH_CHECK(d_in16.size(0) == 2 * na && d_in16.size(1) == 16 &&
                d_in16.size(2) == size_i, "d_in16 (2na,16,I)");
    TORCH_CHECK(c_down_raw.size(0) == 2 * na && c_down_raw.size(1) == 16 &&
                c_down_raw.size(2) == size_h, "c_down (2na,16,H)");
    TORCH_CHECK(up_trellis_ptrs.size(0) == 4 * na, "up tables 4*na");
    TORCH_CHECK(down_trellis_ptrs.size(0) == 2 * na, "down tables 2*na");

    const half* x = (const half*) hidden_state.data_ptr();
    float* out = (float*) output_state.data_ptr();
    const int* rmap = (const int*) row_map.data_ptr();
    const half* rw = (const half*) row_weights.data_ptr();
    const uintptr_t* up_tr = (const uintptr_t*) up_trellis_ptrs.data_ptr();
    const uintptr_t* up_suh = (const uintptr_t*) up_suh_ptrs.data_ptr();
    const uintptr_t* up_svh = (const uintptr_t*) up_svh_ptrs.data_ptr();
    const uintptr_t* dn_tr = (const uintptr_t*) down_trellis_ptrs.data_ptr();
    const uintptr_t* dn_suh = (const uintptr_t*) down_suh_ptrs.data_ptr();
    const uintptr_t* dn_svh = (const uintptr_t*) down_svh_ptrs.data_ptr();
    half* a16_p = (half*) a_had16.data_ptr();
    half* c_up_p = (half*) c_up_raw.data_ptr();
    half* di16_p = (half*) d_in16.data_ptr();
    half* c_dn_p = (half*) c_down_raw.data_ptr();

    const int guarded = m16_is_guarded ? 1 : 0;

    // 1: input staging -> a_had16 (interleaved; base-only: 2*na slots)
    {
        const int tasks = 2 * na * 8 * (size_h / 128);
        const int blocks = CEIL_DIVIDE(tasks, 4);
        decode_wave_m16_stage_in_kernel<<<blocks, 128, 0, stream>>>
            (x, rmap, up_suh, a16_p, 2 * na, na, size_h, guarded);
    }

    // 2: up wave — uni_m16 (m16g: 4th arg = row_map, guard in prologue)
    {
        void* args[] = { (void*) &up_tr, (void*) &a16_p, (void*) &c_up_p,
                         (void*) &rmap };
        drv_check16(p16_cuLaunchKernel(m16_fns[0], 768, 1, 1, 512, 1, 1, 0,
                                       (CUstream) stream, args, nullptr),
                    "uni_m16");
    }

    // 3: activation + down staging -> d_in16 (interleaved)
    {
        const int tasks = na * 8 * (size_i / 128);
        const int blocks = CEIL_DIVIDE(tasks, 4);
        decode_wave_m16_act_stage_kernel<<<blocks, 128, 0, stream>>>
            (c_up_p, di16_p, up_svh, dn_suh, na, size_i, act_limit,
             rmap, guarded);
    }

    // 4: down wave — k1_m16, grid 6*(H/32) = 1152
    {
        void* args[] = { (void*) &dn_tr, (void*) &di16_p, (void*) &c_dn_p,
                         (void*) &rmap };
        drv_check16(p16_cuLaunchKernel(m16_fns[1], dn_grid, 1, 1, 512, 1,
                                       1, 0, (CUstream) stream, args,
                                       nullptr), "k1_m16");
    }

    // 5: output hadamard + weighted atomic scatter per (token, expert)
    {
        const int tasks = na * 16 * (size_h / 128);
        const int blocks = CEIL_DIVIDE(tasks, 4);
        const int smem = 4 * 128 * sizeof(float);
        decode_wave_m16_out_kernel<<<blocks, 128, smem, stream>>>
            (c_dn_p, out, rmap, rw, dn_svh, na, size_h);
    }

    cuda_check(cudaPeekAtLastError());
}
