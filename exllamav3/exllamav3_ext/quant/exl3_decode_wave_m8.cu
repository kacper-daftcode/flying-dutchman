#include <cuda_fp16.h>
#include <cuda.h>
#include "exl3_decode_wave_m8.cuh"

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
// Driver API via dlopen (the ext links only the runtime; the house pattern
// for SASS cubin loaders is runtime binding of libcuda -- see moe_w2_cubit).

static CUresult (*p_cuModuleLoad)(CUmodule*, const char*) = nullptr;
static CUresult (*p_cuModuleGetFunction)(CUfunction*, CUmodule,
                                         const char*) = nullptr;
static CUresult (*p_cuLaunchKernel)(CUfunction, unsigned, unsigned, unsigned,
                                    unsigned, unsigned, unsigned, unsigned,
                                    CUstream, void**, void**) = nullptr;
static CUresult (*p_cuGetErrorString)(CUresult, const char**) = nullptr;

static bool m8_drv_open()
{
    void* h = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
    if (!h) return false;
    p_cuModuleLoad = (decltype(p_cuModuleLoad)) dlsym(h, "cuModuleLoad");
    p_cuModuleGetFunction =
        (decltype(p_cuModuleGetFunction)) dlsym(h, "cuModuleGetFunction");
    p_cuLaunchKernel =
        (decltype(p_cuLaunchKernel)) dlsym(h, "cuLaunchKernel");
    p_cuGetErrorString =
        (decltype(p_cuGetErrorString)) dlsym(h, "cuGetErrorString");
    return p_cuModuleLoad && p_cuModuleGetFunction && p_cuLaunchKernel &&
           p_cuGetErrorString;
}

// ---------------------------------------------------------------------------
// M8 cubin loader (lazy, cached verdict; AFRAG-style degradation contract:
// any failure => unavailable, caller falls back to the existing routes).

// [N] F-B2 (tor B K=6144): loader per-geometria. geom 0 = H4096 (DS4,
// pelny zestaw dualny 4 kanonow), geom 1 = H6144 (GLM base-only: tylko
// uni_k6144 + k1_n6144; ucb2/dn3 = nullptr => strumien delta wylaczony,
// kwadranty delta buforow utrzymuje ZEROWE glue przy alokacji).
static CUfunction m8_fns[2][4] = {};   // [geom][uni, ucb2, k1, dn3]
static int m8_states[2] = { -1, -1 };  // -1 unknown, 0 unavailable, 1 loaded
static bool m8_guardeds[2] = { false, false };
static bool m8_drv_ready = false;
// aliasy zgodnosci (DS4 = geom 0) dla sciezek ponizej
#define m8_fn_uni  (m8_fns[0][0])
#define m8_fn_ucb2 (m8_fns[0][1])
#define m8_fn_k1   (m8_fns[0][2])
#define m8_fn_dn3  (m8_fns[0][3])

static void drv_check(CUresult r, const char* what)
{
    if (r != CUDA_SUCCESS)
    {
        const char* s = nullptr;
        if (p_cuGetErrorString) p_cuGetErrorString(r, &s);
        TORCH_CHECK(false, "decode wave m8 driver API: ", what, ": ",
                    s ? s : "?");
    }
}

static bool m8_try_load_set(int geom, const char* dir,
                            const char* const files[4])
{
    static const char* const entries[4] = {
        "exl3_wave_uni_k2cb0", "exl3_wave_ucb2",
        "exl3_wave_k1cb0", "exl3_wave_dn3" };
    for (int i = 0; i < 4; ++i)
    {
        if (!files[i]) { m8_fns[geom][i] = nullptr; continue; }
        const std::string path = std::string(dir) + "/" + files[i];
        CUmodule mod = nullptr;
        if (p_cuModuleLoad(&mod, path.c_str()) != CUDA_SUCCESS) return false;
        if (p_cuModuleGetFunction(&m8_fns[geom][i], mod, entries[i])
            != CUDA_SUCCESS)
            return false;
    }
    return true;
}

static bool m8_try_load(int geom)
{
    const char* dir = std::getenv("VLLM_MOE_W2_EXL3_WAVE_M8_CUBIN_DIR");
    if (!dir || !dir[0]) return false;
    if (!m8_drv_ready) m8_drv_ready = m8_drv_open();
    if (!m8_drv_ready) return false;
    cudaFree(nullptr);   // bind the primary context on this thread
    // capture-safe F2 [E]: preferuj kanony z guardem pustej grupy (m8g,
    // ABI 4-ptr; wymagane przez trasę w grafach — stała liczba grup G=T,
    // puste grupy wychodzą w prologu za ~4.5 us zamiast ~100).
    if (geom == 0)
    {
        static const char* const guarded[4] = {
            "uni_m8g.cubin", "ucb2_m8g.cubin", "k1_m8g.cubin",
            "dn3_m8g.cubin" };
        static const char* const plain[4] = {
            "uni_m8.cubin", "ucb2_m8.cubin", "k1_m8.cubin", "dn3_m8.cubin" };
        if (m8_try_load_set(0, dir, guarded))
        { m8_guardeds[0] = true; return true; }
        m8_guardeds[0] = false;
        return m8_try_load_set(0, dir, plain);
    }
    // geom 1: GLM base-only (K=6144) — [N] F-B0/F-B2; brak kanonow delta
    // przy tej geometrii jest KONTRAKTEM (ucb2/dn3 nullptr).
    static const char* const guarded6[4] = {
        "uni_m8g_k6144.cubin", nullptr, "k1_m8g_n6144.cubin", nullptr };
    static const char* const plain6[4] = {
        "uni_m8_k6144.cubin", nullptr, "k1_m8_n6144.cubin", nullptr };
    if (m8_try_load_set(1, dir, guarded6))
    { m8_guardeds[1] = true; return true; }
    m8_guardeds[1] = false;
    return m8_try_load_set(1, dir, plain6);
}

static inline int m8_geom_of(int64_t size_h)
{
    return size_h == 6144 ? 1 : 0;
}

bool exl3_wave_m8_available(int64_t size_h)
{
    const int g = m8_geom_of(size_h);
    if (m8_states[g] < 0) m8_states[g] = m8_try_load(g) ? 1 : 0;
    return m8_states[g] == 1;
}

bool exl3_wave_m8_guarded(int64_t size_h)
{
    return exl3_wave_m8_available(size_h) && m8_guardeds[m8_geom_of(size_h)];
}

// ---------------------------------------------------------------------------
// Stage 1: per (slot, row) input hadamard. row_map -1 rows are written as
// zeros so the work buffers never need pre-zeroing between groups/layers
// (the m8 GEMVs always process 8 rows; zero rows yield bit-zero outputs).

__global__ __launch_bounds__(512)
static void decode_wave_m8_stage_in_kernel
(
    const half* __restrict__ xs,              // (T, K)
    const int* __restrict__ row_map,          // (6, 8)
    const uintptr_t* __restrict__ suh_ptrs,   // (4*na,)
    half* __restrict__ a_had,                 // (4*na, 8, K)
    const int n_slots,                        // 4*na
    const int num_active,                     // 6
    const int size_k,
    const int guarded                         // 1: kanony m8g (guard) —
                                              // sloty pustych ekspertów
                                              // wolno POMINĄĆ (nieczytane)
)
{
    const int chunks = size_k / 128;
    const int total = n_slots * 8 * chunks;
    const int warps_grid = gridDim.x * blockDim.x / 32;
    const int lane = threadIdx.x % 32;
    int task = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    for (; task < total; task += warps_grid)
    {
        const int slot = task / (8 * chunks);
        const int rem = task % (8 * chunks);
        const int row = rem / chunks;
        const int off = (rem % chunks) * 128;
        // lever pustych grup (charter CS): przy kanonach z guardem slot
        // CAŁKIEM pustego eksperta (row0 == -1 <=> prefix-packing) nie
        // jest czytany przez GEMV — zero-fill zbędny. Przy plain m8
        // (guarded=0) kontrakt zerowania zostaje w całości.
        const int row0 = row_map[(slot % num_active) * 8];
        if (guarded && row0 < 0) continue;
        const int tok = row_map[(slot % num_active) * 8 + row];
        half* dst = a_had + ((size_t) slot * 8 + row) * size_k + off;
        if (tok < 0)
        {
            for (int i = lane; i < 128; i += 32)
                dst[i] = __ushort_as_half(0);
            continue;
        }
        const half* suh = (const half*) suh_ptrs[slot];
        had_hf_r_128_inner<true, false>
        (
            xs + (size_t) tok * size_k + off,
            dst,
            suh + off,
            0.088388347648f
        );
    }
}

// ---------------------------------------------------------------------------
// Stage 3: activation + down staging per (expert, row). Empty rows carry
// zero c_up inputs and produce zero d_in rows (silu(0)*0 == 0), so no
// row_map guard is needed here.

__global__ __launch_bounds__(512)
static void decode_wave_m8_act_stage_kernel
(
    const half* __restrict__ c_up_raw,        // (4*na, 8, I)
    half* __restrict__ d_in,                  // (2*na, 8, I)
    const uintptr_t* __restrict__ up_svh_ptrs,
    const uintptr_t* __restrict__ down_suh_ptrs,
    const int num_active,
    const int size_i,
    const float act_limit,
    const int* __restrict__ row_map,          // (6, 8)
    const int guarded                         // jak w stage_in: pusty
                                              // ekspert pomijany przy m8g
)
{
    const int chunks = size_i / 128;
    const int total = num_active * 8 * chunks;
    const int warps_grid = gridDim.x * blockDim.x / 32;
    int task = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    for (; task < total; task += warps_grid)
    {
        const int e = task / (8 * chunks);
        if (guarded && row_map[e * 8] < 0) continue;
        const int rem = task % (8 * chunks);
        const int row = rem / chunks;
        const int off = (rem % chunks) * 128;
        const size_t r = (size_t) size_i;
        had_hf_r_128_guad_dual_inner
        (
            c_up_raw + (((size_t) (0 * num_active + e)) * 8 + row) * r + off,
            c_up_raw + (((size_t) (1 * num_active + e)) * 8 + row) * r + off,
            c_up_raw + (((size_t) (2 * num_active + e)) * 8 + row) * r + off,
            c_up_raw + (((size_t) (3 * num_active + e)) * 8 + row) * r + off,
            d_in + (((size_t) (0 * num_active + e)) * 8 + row) * r + off,
            d_in + (((size_t) (1 * num_active + e)) * 8 + row) * r + off,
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
}

// ---------------------------------------------------------------------------
// Stage 5: down output hadamard + routing weight + atomic scatter into the
// row's token. Empty rows are skipped (their weight is 0 anyway).

__global__ __launch_bounds__(512)
static void decode_wave_m8_out_kernel
(
    const half* __restrict__ c_down_raw,      // (2*na, 8, H)
    float* __restrict__ output_state,         // (T, H)
    const int* __restrict__ row_map,          // (6, 8)
    const half* __restrict__ row_weights,     // (6, 8)
    const uintptr_t* __restrict__ down_svh_ptrs,
    const int num_active,
    const int size_h
)
{
    const int chunks = size_h / 128;
    const int total = num_active * 8 * chunks;
    const int warps_grid = gridDim.x * blockDim.x / 32;
    int task = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    for (; task < total; task += warps_grid)
    {
        const int e = task / (8 * chunks);
        const int rem = task % (8 * chunks);
        const int row = rem / chunks;
        const int off = (rem % chunks) * 128;
        const int tok = row_map[e * 8 + row];
        if (tok < 0) continue;
        const size_t r = (size_t) size_h;
        had_hf_r_128_d_dual_inner
        (
            c_down_raw + (((size_t) (0 * num_active + e)) * 8 + row) * r + off,
            c_down_raw + (((size_t) (1 * num_active + e)) * 8 + row) * r + off,
            output_state + (size_t) tok * size_h + off,
            ((const half*) down_svh_ptrs[0 * num_active + e]) + off,
            ((const half*) down_svh_ptrs[1 * num_active + e]) + off,
            0.088388347648f * __half2float(row_weights[e * 8 + row])
        );
    }
}

// ---------------------------------------------------------------------------

void exl3_decode_wave_dual_m8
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

    const at::Tensor& a_had,
    const at::Tensor& c_up_raw,
    const at::Tensor& d_in,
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
    // [N] F-B2: tabela geometrii — H4096 = DS4 (zestaw dualny),
    // H6144 = GLM base-only (uni+k1; strumien delta wylaczony).
    TORCH_CHECK(na == 6 && (size_h == 4096 || size_h == 6144)
                && size_i == 2048,
                "decode wave m8: na=6, H=4096|6144, I=2048");
    TORCH_CHECK(exl3_wave_m8_available(size_h),
                "decode wave m8: cubin set unavailable for H=", size_h,
                " (VLLM_MOE_W2_EXL3_WAVE_M8_CUBIN_DIR)");
    const int geom = m8_geom_of(size_h);
    CUfunction* F = m8_fns[geom];
    const bool base_only = (F[1] == nullptr);
    const int dn_grid = 6 * (size_h / 32);   // 768 @4096 | 1152 @6144
    TORCH_CHECK_DTYPE(output_state, kFloat);
    TORCH_CHECK(output_state.size(1) == size_h, "output width");
    TORCH_CHECK(row_map.dtype() == at::kInt &&
                row_map.size(0) == na && row_map.size(1) == 8, "row_map (6,8) int32");
    TORCH_CHECK_DTYPE(row_weights, kHalf);
    TORCH_CHECK(row_weights.size(0) == na && row_weights.size(1) == 8,
                "row_weights (6,8)");
    TORCH_CHECK(a_had.size(0) == 4 * na && a_had.size(1) == 8 &&
                a_had.size(2) == size_h, "a_had (4na,8,H)");
    TORCH_CHECK(c_up_raw.size(0) == 4 * na && c_up_raw.size(1) == 8, "c_up (4na,8,I)");
    TORCH_CHECK(d_in.size(0) == 2 * na && d_in.size(1) == 8 &&
                d_in.size(2) == size_i, "d_in (2na,8,I)");
    TORCH_CHECK(c_down_raw.size(0) == 2 * na && c_down_raw.size(1) == 8 &&
                c_down_raw.size(2) == size_h, "c_down (2na,8,H)");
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
    half* a_had_p = (half*) a_had.data_ptr();
    half* c_up_p = (half*) c_up_raw.data_ptr();
    half* d_in_p = (half*) d_in.data_ptr();
    half* c_dn_p = (half*) c_down_raw.data_ptr();

    at::cuda::CUDAStream side =
        at::cuda::getStreamFromPool(false, hidden_state.device().index());
    static cudaEvent_t ev_fork = nullptr, ev_join_up = nullptr,
                       ev_join_dn = nullptr, ev_act = nullptr;
    if (!ev_fork)
    {
        cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming);
        cudaEventCreateWithFlags(&ev_join_up, cudaEventDisableTiming);
        cudaEventCreateWithFlags(&ev_join_dn, cudaEventDisableTiming);
        cudaEventCreateWithFlags(&ev_act, cudaEventDisableTiming);
    }

    // 1: input staging (-1 rows zeroed; with the guarded canon set,
    //    fully-empty experts are skipped). base-only: tylko 2*na slotow
    //    bazowych — kwadranty delta nieczytane (ucb2 wylaczony).
    const int guarded = m8_guardeds[geom] ? 1 : 0;
    const int in_slots = base_only ? 2 * na : 4 * na;
    {
        const int tasks = in_slots * 8 * (size_h / 128);
        const int blocks = CEIL_DIVIDE(tasks, 4);
        decode_wave_m8_stage_in_kernel<<<blocks, 128, 0, stream>>>
            (x, rmap, up_suh, a_had_p, in_slots, na, size_h, guarded);
    }
    // base_only ([P]): zadnego forka side-streamu — GLM nie ma strumienia
    // delty, a para record+wait na grupe kosztuje w grafie i w eager
    // (x4 na call; przy G=ceil(kT/6) grupy bywaja puste — czysty podatek).
    // Sciezka z delta (DS4) bez zmian.
    if (!base_only)
    {
        cudaEventRecord(ev_fork, stream);
        cudaStreamWaitEvent(side.stream(), ev_fork, 0);
    }

    // 2: up wave — uni_m8 (main) || ucb2_m8 (side), grid 768x512
    // (m8g: 4. arg = row_map — guard pustej grupy w prologu kanonu)
    {
        void* args[] = { (void*) &up_tr, (void*) &a_had_p, (void*) &c_up_p,
                         (void*) &rmap };
        drv_check(p_cuLaunchKernel(F[0], 768, 1, 1, 512, 1, 1, 0,
                                   (CUstream) stream, args, nullptr), "uni_m8");
    }
    if (!base_only)
    {
        const uintptr_t* tr2 = up_tr + 2 * na;
        const half* a2 = a_had_p + (size_t) 2 * na * 8 * size_h;
        half* c2 = c_up_p + (size_t) 2 * na * 8 * size_i;
        void* args[] = { (void*) &tr2, (void*) &a2, (void*) &c2,
                         (void*) &rmap };
        drv_check(p_cuLaunchKernel(F[1], 768, 1, 1, 512, 1, 1, 0,
                                 (CUstream) side.stream(), args, nullptr),
                  "launch ucb2_m8");
    }
    if (!base_only)
    {
        cudaEventRecord(ev_join_up, side.stream());
        cudaStreamWaitEvent(stream, ev_join_up, 0);
    }

    // 3: activation + down staging (all 8 rows; zero rows stay zero;
    //    with the guarded canon set, fully-empty experts are skipped)
    {
        const int tasks = na * 8 * (size_i / 128);
        const int blocks = CEIL_DIVIDE(tasks, 4);
        decode_wave_m8_act_stage_kernel<<<blocks, 128, 0, stream>>>
            (c_up_p, d_in_p, up_svh, dn_suh, na, size_i, act_limit,
             rmap, guarded);
    }
    if (!base_only)
    {
        cudaEventRecord(ev_act, stream);
        cudaStreamWaitEvent(side.stream(), ev_act, 0);
    }

    // 4: down wave — k1_m8 (main) || dn3_m8 (side); grid = 6*(H/32)
    {
        void* args[] = { (void*) &dn_tr, (void*) &d_in_p, (void*) &c_dn_p,
                         (void*) &rmap };
        drv_check(p_cuLaunchKernel(F[2], dn_grid, 1, 1, 512, 1, 1, 0,
                                 (CUstream) stream, args, nullptr),
                  "launch k1_m8");
    }
    if (!base_only)
    {
        const uintptr_t* tr3 = dn_tr + na;
        const half* a3 = d_in_p + (size_t) na * 8 * size_i;
        half* c3 = c_dn_p + (size_t) na * 8 * size_h;
        void* args[] = { (void*) &tr3, (void*) &a3, (void*) &c3,
                         (void*) &rmap };
        drv_check(p_cuLaunchKernel(F[3], dn_grid, 1, 1, 512, 1, 1, 0,
                                 (CUstream) side.stream(), args, nullptr),
                  "launch dn3_m8");
    }
    if (!base_only)
    {
        cudaEventRecord(ev_join_dn, side.stream());
        cudaStreamWaitEvent(stream, ev_join_dn, 0);
    }

    // 5: output hadamard + weighted atomic scatter per (token, expert)
    {
        const int tasks = na * 8 * (size_h / 128);
        const int blocks = CEIL_DIVIDE(tasks, 4);
        const int smem = 4 * 128 * sizeof(float);
        decode_wave_m8_out_kernel<<<blocks, 128, smem, stream>>>
            (c_dn_p, out, rmap, rw, dn_svh, na, size_h);
    }

    cuda_check(cudaPeekAtLastError());
}
