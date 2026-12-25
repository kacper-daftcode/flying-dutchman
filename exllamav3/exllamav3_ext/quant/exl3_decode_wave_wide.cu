#include <cuda_fp16.h>
#include <cuda.h>
#include "exl3_decode_wave_wide.cuh"

#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <cstdlib>
#include <string>
#include <vector>
#include <dlfcn.h>
#include <unistd.h>
#include "../util.h"
#include "../util.cuh"
#include "hadamard_inner.cuh"
#include "exl3_moe_common.cuh"

// ---------------------------------------------------------------------------
// Wide-grid decode wave (see exl3_decode_wave_wide.cuh). Driver API via
// dlopen: the house pattern of the SASS cubin loaders (exl3_decode_wave_m8.cu).

static CUresult (*pw_cuModuleLoad)(CUmodule*, const char*) = nullptr;
static CUresult (*pw_cuModuleGetFunction)(CUfunction*, CUmodule,
                                          const char*) = nullptr;
static CUresult (*pw_cuLaunchKernel)(CUfunction, unsigned, unsigned, unsigned,
                                     unsigned, unsigned, unsigned, unsigned,
                                     CUstream, void**, void**) = nullptr;
static CUresult (*pw_cuGetErrorString)(CUresult, const char**) = nullptr;

static bool wide_drv_open()
{
    void* h = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
    if (!h) return false;
    pw_cuModuleLoad = (decltype(pw_cuModuleLoad)) dlsym(h, "cuModuleLoad");
    pw_cuModuleGetFunction =
        (decltype(pw_cuModuleGetFunction)) dlsym(h, "cuModuleGetFunction");
    pw_cuLaunchKernel =
        (decltype(pw_cuLaunchKernel)) dlsym(h, "cuLaunchKernel");
    pw_cuGetErrorString =
        (decltype(pw_cuGetErrorString)) dlsym(h, "cuGetErrorString");
    return pw_cuModuleLoad && pw_cuModuleGetFunction && pw_cuLaunchKernel
        && pw_cuGetErrorString;
}

static void wide_drv_check(CUresult r, const char* what)
{
    if (r != CUDA_SUCCESS)
    {
        const char* s = nullptr;
        if (pw_cuGetErrorString) pw_cuGetErrorString(r, &s);
        TORCH_CHECK(false, "decode wave wide driver API: ", what, ": ",
                    s ? s : "?");
    }
}

// ---------------------------------------------------------------------------
// Canon registry: [bits - 3][geometry][guarded]. Lazy, cached verdict; any
// failure => unavailable (AFRAG-style degradation, never throws).

#define WIDE_BITS_LO 3
#define WIDE_BITS_HI 6
#define WIDE_GEOMS 3                 // 0: I = 2048 (whole expert), 1: I = 512 (TP4 slice), 2: I = 256 (TP8 slice)
#define WIDE_MAX_TOKENS 256          // builder: token rows per step (8 bitmap words)
#define WIDE_MAX_EXPERTS 1024        // builder: experts per layer

struct WideSet
{
    CUfunction up = nullptr;
    CUfunction dn = nullptr;
    int state = -1;                  // -1 unknown, 0 unavailable, 1 loaded
    CUfunction dn_cm = nullptr;      // column-major guarded down canon (TP4 slice only), opt-in
    int cm_state = -1;               // -1 unknown, 0 unavailable, 1 loaded
    std::string note;
};

static WideSet w_sets[WIDE_BITS_HI - WIDE_BITS_LO + 1][WIDE_GEOMS][2];
static bool w_drv_ready = false;

static inline int wide_geom_of(int64_t size_h, int64_t size_i)
{
    if (size_h != 6144) return -1;
    if (size_i == 2048) return 0;
    if (size_i == 512) return 1;
    if (size_i == 256) return 2;
    return -1;
}

static inline const char* wide_l2_policy_tag()
{
    const char* pol = std::getenv("VLLM_MOE_W2_EXL3_L2_POLICY");
    if (pol && (std::string(pol) == "evict_normal" || std::string(pol) == "l2norm"))
        return "l2norm";
    return "l2ef";
}

static bool wide_load_pair(
    const char* dir,
    const std::string& up_file,
    const std::string& dn_file,
    const std::string& up_entry,
    const std::string& dn_entry,
    WideSet& ws,
    std::string& err
)
{
    const std::string files[2] = { up_file, dn_file };
    const std::string entries[2] = { up_entry, dn_entry };
    const std::string paths[2] = {
        std::string(dir) + "/" + files[0],
        std::string(dir) + "/" + files[1],
    };
    for (int i = 0; i < 2; ++i)
    {
        if (access(paths[i].c_str(), R_OK) != 0)
        { err = "cannot load " + paths[i]; return false; }
    }
    CUfunction fns[2] = { nullptr, nullptr };
    for (int i = 0; i < 2; ++i)
    {
        CUmodule mod = nullptr;
        if (pw_cuModuleLoad(&mod, paths[i].c_str()) != CUDA_SUCCESS)
        { err = "cannot load " + paths[i]; return false; }
        if (pw_cuModuleGetFunction(&fns[i], mod, entries[i].c_str())
            != CUDA_SUCCESS)
        { err = "no entry " + entries[i] + " in " + paths[i]; return false; }
    }
    ws.up = fns[0];
    ws.dn = fns[1];
    ws.note = std::string("loaded ") + dir + "/{" + up_file + "," + dn_file + "}";
    return true;
}

static bool wide_try_load(WideSet& ws, int bits, int geom, bool guarded)
{
    const char* dir = std::getenv("VLLM_MOE_W2_EXL3_WAVE_WIDE_CUBIN_DIR");
    if (!dir || !dir[0]) dir = std::getenv("VLLM_MOE_W2_EXL3_WAVE_M8_CUBIN_DIR");
    if (!dir || !dir[0]) { ws.note = "no cubin directory in the environment"; return false; }
    if (!w_drv_ready) w_drv_ready = wide_drv_open();
    if (!w_drv_ready) { ws.note = "libcuda.so.1 not bound"; return false; }
    cudaFree(nullptr);   // bind the primary context on this thread
    const std::string k = std::to_string(bits);
    const std::string up_suffix = geom == 1 ? "_n512" : (geom == 2 ? "_n256" : "");
    const std::string dn_suffix = geom == 1 ? "_k512_n6144" : (geom == 2 ? "_k256_n6144" : "_n6144");
    const std::string up_file = "uk" + k + (guarded ? "_m8w" : "_m8")
        + "_k6144" + up_suffix + ".cubin";
    const std::string dn_file = "dk" + k + (guarded ? "_m8g" : "_m8")
        + dn_suffix + ".cubin";
    const std::string up_entry = "exl3_wave_uk" + k + "cb2";
    const std::string dn_entry = "exl3_wave_dk" + k + "cb2";
    std::string err_primary;
    if (wide_load_pair(dir, up_file, dn_file, up_entry, dn_entry, ws, err_primary))
        return true;

    // Fallback for directories emitted by gen_glm54_exl3_sass.py (--mode moe-m8,
    // guarded TP4/TP8 slices, entry symbol == cubin stem).
    if (guarded && (geom == 1 || geom == 2))
    {
        const std::string n_str = geom == 1 ? "512" : "256";
        const std::string pol = wide_l2_policy_tag();
        const std::string up_entry_g = "glm54_moe_uk" + k + "_m8g_k6144_n" + n_str + "_" + pol;
        const std::string dn_entry_g = "glm54_moe_dk" + k + "_m8g_k" + n_str + "_n6144_" + pol;
        std::string err_fallback;
        if (wide_load_pair(dir, up_entry_g + ".cubin", dn_entry_g + ".cubin",
                           up_entry_g, dn_entry_g, ws, err_fallback))
            return true;
        ws.note = err_primary + " (fallback: " + err_fallback + ")";
        return false;
    }

    ws.note = err_primary;
    return false;
}

// ---------------------------------------------------------------------------
// OPT-IN: the column-major guarded down canon of the TP4 slice,
// dk{K}_m8cg_k512_n6144 (same parameters, planes, A layout and row map as
// dk{K}_m8g_k512_n6144; launch = slots x 12 CTAs x 512 threads instead of
// slots x 192 x 256). Taken only when VLLM_MOE_W2_EXL3_WIDE_DOWN_CM=1, the
// canon file is in the cubin directory, the call is guarded, I = 512 and the
// grid has at least VLLM_MOE_W2_EXL3_WIDE_DOWN_CM_MIN_SLOTS slots (default
// 128: below that the 256-thread canon is the faster one). The choice depends
// on the grid size alone, so it is fixed per captured row count.

static bool wide_cm_enabled()
{
    static int v = -1;
    if (v < 0)
    {
        const char* e = std::getenv("VLLM_MOE_W2_EXL3_WIDE_DOWN_CM");
        v = (e && e[0] == '1') ? 1 : 0;
    }
    return v == 1;
}

static int wide_cm_min_slots()
{
    static int v = -1;
    if (v < 0)
    {
        const char* e = std::getenv("VLLM_MOE_W2_EXL3_WIDE_DOWN_CM_MIN_SLOTS");
        v = (e && e[0]) ? std::atoi(e) : 128;
        if (v < 1) v = 1;
    }
    return v;
}

static CUfunction wide_dn_cm(WideSet& ws, int bits)
{
    if (ws.cm_state < 0)
    {
        ws.cm_state = 0;
        const char* dir = std::getenv("VLLM_MOE_W2_EXL3_WAVE_WIDE_CUBIN_DIR");
        if (!dir || !dir[0]) dir = std::getenv("VLLM_MOE_W2_EXL3_WAVE_M8_CUBIN_DIR");
        if (dir && dir[0] && w_drv_ready)
        {
            const std::string k = std::to_string(bits);
            const std::string file = "dk" + k + "_m8cg_k512_n6144.cubin";
            const std::string path = std::string(dir) + "/" + file;
            const std::string entry = "exl3_wave_dk" + k + "cb2";
            CUmodule mod = nullptr;
            CUfunction fn = nullptr;
            if (pw_cuModuleLoad(&mod, path.c_str()) == CUDA_SUCCESS
                && pw_cuModuleGetFunction(&fn, mod, entry.c_str()) == CUDA_SUCCESS)
            {
                ws.dn_cm = fn;
                ws.cm_state = 1;
                ws.note += " + column-major down " + file + " from "
                    + std::to_string(wide_cm_min_slots()) + " slots";
            }
        }
    }
    return ws.cm_state == 1 ? ws.dn_cm : nullptr;
}

static WideSet* wide_set(int64_t bits, int64_t size_h, int64_t size_i,
                         bool guarded)
{
    const int geom = wide_geom_of(size_h, size_i);
    if (geom < 0 || bits < WIDE_BITS_LO || bits > WIDE_BITS_HI) return nullptr;
    WideSet& ws = w_sets[bits - WIDE_BITS_LO][geom][guarded ? 1 : 0];
    if (ws.state < 0)
        ws.state = wide_try_load(ws, (int) bits, geom, guarded) ? 1 : 0;
    return &ws;
}

bool exl3_wave_wide_available(int64_t bits, int64_t size_h, int64_t size_i,
                              bool guarded)
{
    WideSet* ws = wide_set(bits, size_h, size_i, guarded);
    return ws && ws->state == 1;
}

std::string exl3_wave_wide_describe()
{
    std::string s;
    for (int b = WIDE_BITS_LO; b <= WIDE_BITS_HI; ++b)
        for (int g = 0; g < WIDE_GEOMS; ++g)
            for (int gd = 0; gd < 2; ++gd)
            {
                const WideSet& ws = w_sets[b - WIDE_BITS_LO][g][gd];
                if (ws.state < 0) continue;
                s += "k" + std::to_string(b)
                    + (g == 0 ? " i2048 " : (g == 1 ? " i512 " : " i256 "))
                    + (gd ? "guarded: " : "plain: ") + ws.note + "\n";
            }
    return s;
}

int64_t exl3_wave_wide_slot_cap(int64_t tokens, int64_t topk, int64_t reach)
{
    TORCH_CHECK(tokens >= 1 && topk >= 1 && reach >= 1, "slot cap arguments");
    const int64_t pairs = tokens * topk;
    const int64_t u = pairs < reach ? pairs : reach;
    return u + (pairs - u) / 8;
}

// ---------------------------------------------------------------------------
// Launch 0: routing -> slot tables, one CTA.
//   smem: mask[E][W] (bit t of expert e = token t routes to e with a nonzero
//   weight), nsl[E] (slots of e), base[E + 1] (exclusive prefix sum).
// Every expert is written by exactly one thread (its own), every empty slot
// by exactly one thread: no write races, no atomics on the outputs.

__global__ __launch_bounds__(256)
static void wide_build_slots_kernel
(
    const void* __restrict__ ids_v,           // (T, k) int64 | int32
    const void* __restrict__ wts_v,           // (T, k) float32 | half
    const int64_t* __restrict__ ptab,         // (9, E)
    int* __restrict__ row_map,                // (n_cap, 8)
    float* __restrict__ row_w,                // (n_cap, 8)
    int64_t* __restrict__ stab,               // (9 * n_cap)
    int* __restrict__ n_live_out,             // (2,)
    const int T, const int k, const int E, const int n_cap,
    const int ids32, const int wts16, const int anchor
)
{
    extern __shared__ uint32_t wide_sm[];
    const int W = (T + 31) >> 5;
    uint32_t* mask = wide_sm;
    int* nsl = (int*) (wide_sm + E * W);
    int* base = nsl + E;
    const int tid = threadIdx.x;
    const int nt = blockDim.x;
    const int N = T * k;

    auto id_of = [&](int i) -> int64_t
    {
        return ids32 ? (int64_t) ((const int*) ids_v)[i]
                     : ((const int64_t*) ids_v)[i];
    };
    auto w_of = [&](int i) -> float
    {
        return wts16 ? __half2float(((const half*) wts_v)[i])
                     : ((const float*) wts_v)[i];
    };

    for (int i = tid; i < E * W; i += nt) mask[i] = 0u;
    __syncthreads();

    for (int i = tid; i < N; i += nt)
    {
        const int64_t e = id_of(i);
        if (e < 0 || e >= E || w_of(i) == 0.0f) continue;
        const int t = i / k;
        atomicOr(&mask[(int) e * W + (t >> 5)], 1u << (t & 31));
    }
    __syncthreads();

    for (int e = tid; e < E; e += nt)
    {
        int c = 0;
        for (int w = 0; w < W; ++w) c += __popc(mask[e * W + w]);
        nsl[e] = (c + 7) >> 3;
    }
    __syncthreads();

    for (int e = tid; e < E; e += nt)
    {
        int b = 0;
        for (int j = 0; j < e; ++j) b += nsl[j];
        base[e] = b;
        if (e == E - 1) base[E] = b + nsl[e];
    }
    __syncthreads();

    const int n_live = base[E];
    if (tid == 0)
    {
        n_live_out[0] = n_live;
        n_live_out[1] = n_live > n_cap ? 1 : 0;
    }
    const size_t nc = (size_t) n_cap;

    // live slots: thread e owns the slots [base[e], base[e] + nsl[e])
    for (int e = tid; e < E; e += nt)
    {
        const int ns = nsl[e];
        if (ns == 0) continue;
        const int s0 = base[e];
        int64_t p[9];
        #pragma unroll
        for (int r = 0; r < 9; ++r) p[r] = ptab[(size_t) r * E + e];
        for (int j = 0; j < ns; ++j)
        {
            const int s = s0 + j;
            if (s >= n_cap) break;
            stab[2 * (size_t) s] = p[0];
            stab[2 * (size_t) s + 1] = p[1];
            stab[2 * nc + 2 * (size_t) s] = p[2];
            stab[2 * nc + 2 * (size_t) s + 1] = p[3];
            stab[4 * nc + 2 * (size_t) s] = p[4];
            stab[4 * nc + 2 * (size_t) s + 1] = p[5];
            stab[6 * nc + s] = p[6];
            stab[7 * nc + s] = p[7];
            stab[8 * nc + s] = p[8];
        }
        int r = 0;
        for (int w = 0; w < W; ++w)
        {
            uint32_t m = mask[e * W + w];
            while (m)
            {
                const int t = w * 32 + (__ffs((int) m) - 1);
                m &= m - 1u;
                float acc = 0.0f;
                for (int j = 0; j < k; ++j)
                    if (id_of(t * k + j) == (int64_t) e) acc += w_of(t * k + j);
                const int s = s0 + (r >> 3);
                if (s < n_cap)
                {
                    row_map[s * 8 + (r & 7)] = t;
                    row_w[s * 8 + (r & 7)] = acc;
                }
                ++r;
            }
        }
        for (; r < ns * 8; ++r)
        {
            const int s = s0 + (r >> 3);
            if (s < n_cap)
            {
                row_map[s * 8 + (r & 7)] = -1;
                row_w[s * 8 + (r & 7)] = 0.0f;
            }
        }
    }

    // empty slots: dereferenceable pointers (the anchor expert), rows -1
    {
        int64_t p[9];
        #pragma unroll
        for (int r = 0; r < 9; ++r) p[r] = ptab[(size_t) r * E + anchor];
        for (int s = n_live + tid; s < n_cap; s += nt)
        {
            #pragma unroll
            for (int r = 0; r < 8; ++r)
            {
                row_map[s * 8 + r] = -1;
                row_w[s * 8 + r] = 0.0f;
            }
            stab[2 * (size_t) s] = p[0];
            stab[2 * (size_t) s + 1] = p[1];
            stab[2 * nc + 2 * (size_t) s] = p[2];
            stab[2 * nc + 2 * (size_t) s + 1] = p[3];
            stab[4 * nc + 2 * (size_t) s] = p[4];
            stab[4 * nc + 2 * (size_t) s + 1] = p[5];
            stab[6 * nc + s] = p[6];
            stab[7 * nc + s] = p[7];
            stab[8 * nc + s] = p[8];
        }
    }
}

// ---------------------------------------------------------------------------
// Launch 1: input hadamard * suh per (up slot, row). -1 rows of a live slot
// are written as zeros (the canons always process 8 rows; zero rows give
// bit-zero outputs). With guarded canons a slot whose row 0 is -1 is
// skipped (its CTAs leave in the guard, the slot is never read). The tail
// of the task list zeroes the output rows when asked, so the layer needs
// no separate memset launch.

__global__ __launch_bounds__(128)
static void wide_stage_in_kernel
(
    const half* __restrict__ xs,              // (T, K)
    const int* __restrict__ row_map,          // (n, 8)
    const uintptr_t* __restrict__ suh_ptrs,   // (2n,)
    half* __restrict__ a_had,                 // (2n, 8, K)
    float* __restrict__ out_zero,             // (T, K) or nullptr
    const int n_up_slots, const int size_k, const int n_tok,
    const int guarded
)
{
    const int chunks = size_k / 128;
    const int total_in = n_up_slots * 8 * chunks;
    const int total = total_in + (out_zero ? n_tok * chunks : 0);
    const int warps_grid = gridDim.x * blockDim.x / 32;
    const int lane = threadIdx.x % 32;
    int task = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    for (; task < total; task += warps_grid)
    {
        if (task >= total_in)
        {
            float4* dst = (float4*) (out_zero + (size_t) (task - total_in) * 128);
            dst[lane] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            continue;
        }
        const int slot = task / (8 * chunks);
        const int rem = task % (8 * chunks);
        const int row = rem / chunks;
        const int off = (rem % chunks) * 128;
        const int e = slot >> 1;
        if (guarded && row_map[e * 8] < 0) continue;
        const int tok = row_map[e * 8 + row];
        half* dst = a_had + ((size_t) slot * 8 + row) * size_k + off;
        if (tok < 0)
        {
            for (int i = lane; i < 128; i += 32)
                dst[i] = __ushort_as_half(0);
            continue;
        }
        had_hf_r_128_inner<true, false>
        (
            xs + (size_t) tok * size_k + off, dst,
            ((const half*) suh_ptrs[slot]) + off, 0.088388347648f
        );
    }
}

// Launch 3: d_in = had( silu(had(c_gate) * svh_g) * (had(c_up) * svh_u) * suh_d )

__global__ __launch_bounds__(128)
static void wide_act_kernel
(
    const half* __restrict__ c_up,            // (2n, 8, I)
    half* __restrict__ d_in,                  // (n, 8, I)
    const int* __restrict__ row_map,          // (n, 8)
    const uintptr_t* __restrict__ up_svh,     // (2n,)
    const uintptr_t* __restrict__ dn_suh,     // (n,)
    const int n, const int size_i, const float act_limit
)
{
    const int chunks = size_i / 128;
    const int total = n * 8 * chunks;
    const int warps_grid = gridDim.x * blockDim.x / 32;
    int task = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    for (; task < total; task += warps_grid)
    {
        const int e = task / (8 * chunks);
        if (row_map[e * 8] < 0) continue;
        const int rem = task % (8 * chunks);
        const int row = rem / chunks;
        const int off = (rem % chunks) * 128;
        const size_t r = (size_t) size_i;
        had_hf_r_128_guad_inner
        (
            c_up + ((size_t) (2 * e) * 8 + row) * r + off,
            c_up + ((size_t) (2 * e + 1) * 8 + row) * r + off,
            d_in + ((size_t) e * 8 + row) * r + off,
            ((const half*) up_svh[2 * e]) + off,
            ((const half*) up_svh[2 * e + 1]) + off,
            ((const half*) dn_suh[e]) + off,
            0.088388347648f, act_limit, MOE_ACT_SILU
        );
    }
}

// Launch 5: out[tok] += had(c_down) * svh_d * routing weight (atomic)

__global__ __launch_bounds__(128)
static void wide_out_kernel
(
    const half* __restrict__ c_down,          // (n, 8, H)
    float* __restrict__ out,                  // (T, H)
    const int* __restrict__ row_map,          // (n, 8)
    const float* __restrict__ row_w,          // (n, 8)
    const uintptr_t* __restrict__ dn_svh,     // (n,)
    const int n, const int size_h
)
{
    const int chunks = size_h / 128;
    const int total = n * 8 * chunks;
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
        had_hf_r_128_d_inner
        (
            c_down + ((size_t) e * 8 + row) * size_h + off,
            out + (size_t) tok * size_h + off,
            ((const half*) dn_svh[e]) + off,
            0.088388347648f * row_w[e * 8 + row]
        );
    }
}

// ---------------------------------------------------------------------------
// One layer call as raw pointers; shared by the serving entry points and
// the measurement loop.

struct WideCall
{
    const half* x; float* out;
    const int* rmap; const float* rw;
    const int64_t* stab; size_t n_cap;
    half* a_had; half* c_up; half* d_in; half* c_down;
    int T, H, I, n, guarded, zero_out;
    unsigned dn_block, dn_groups;
    float act_limit;
    CUfunction f_up, f_dn;
};

struct WideBuild
{
    const void* ids; const void* wts; const int64_t* ptab;
    int* rmap; float* rw; int64_t* stab; int* n_live;
    int T, k, E, n_cap, ids32, wts16, anchor;
};

static inline int wide_blocks(int64_t tasks)
{
    return (int) CEIL_DIVIDE(tasks, (int64_t) 4);
}

static void wide_launch_build(cudaStream_t stream, const WideBuild& b)
{
    const int W = (b.T + 31) >> 5;
    const size_t smem = ((size_t) b.E * W + 2 * (size_t) b.E + 1) * sizeof(uint32_t);
    wide_build_slots_kernel<<<1, 256, smem, stream>>>
        (b.ids, b.wts, b.ptab, b.rmap, b.rw, b.stab, b.n_live,
         b.T, b.k, b.E, b.n_cap, b.ids32, b.wts16, b.anchor);
}

static void wide_launch_layer(cudaStream_t stream, const WideCall& c,
                              int phases, cudaEvent_t* ev)
{
    const uintptr_t* up_tr = (const uintptr_t*) c.stab;
    const uintptr_t* up_suh = (const uintptr_t*) (c.stab + 2 * c.n_cap);
    const uintptr_t* up_svh = (const uintptr_t*) (c.stab + 4 * c.n_cap);
    const uintptr_t* dn_tr = (const uintptr_t*) (c.stab + 6 * c.n_cap);
    const uintptr_t* dn_suh = (const uintptr_t*) (c.stab + 7 * c.n_cap);
    const uintptr_t* dn_svh = (const uintptr_t*) (c.stab + 8 * c.n_cap);
    const int n = c.n;

    if (phases & 1)
    {
        const int64_t tasks = (int64_t) 2 * n * 8 * (c.H / 128)
            + (c.zero_out ? (int64_t) c.T * (c.H / 128) : 0);
        wide_stage_in_kernel<<<wide_blocks(tasks), 128, 0, stream>>>
            (c.x, c.rmap, up_suh, c.a_had, c.zero_out ? c.out : nullptr,
             2 * n, c.H, c.T, c.guarded);
    }
    if (ev) cudaEventRecord(ev[0], stream);
    if (phases & 2)
    {
        const half* a = c.a_had;
        half* cu = c.c_up;
        void* args[] = { (void*) &up_tr, (void*) &a, (void*) &cu,
                         (void*) &c.rmap };
        wide_drv_check(pw_cuLaunchKernel(
            c.f_up, (unsigned) (2 * n) * (unsigned) (c.I / 32), 1, 1,
            512, 1, 1, 0, (CUstream) stream, args, nullptr), "up canon");
    }
    if (ev) cudaEventRecord(ev[1], stream);
    if (phases & 4)
        wide_act_kernel
            <<<wide_blocks((int64_t) n * 8 * (c.I / 128)), 128, 0, stream>>>
            (c.c_up, c.d_in, c.rmap, up_svh, dn_suh, n, c.I, c.act_limit);
    if (ev) cudaEventRecord(ev[2], stream);
    if (phases & 8)
    {
        const half* a = c.d_in;
        half* cd = c.c_down;
        void* args[] = { (void*) &dn_tr, (void*) &a, (void*) &cd,
                         (void*) &c.rmap };
        wide_drv_check(pw_cuLaunchKernel(
            c.f_dn, (unsigned) n * c.dn_groups, 1, 1,
            c.dn_block, 1, 1, 0, (CUstream) stream, args, nullptr),
            "down canon");
    }
    if (ev) cudaEventRecord(ev[3], stream);
    if (phases & 16)
        wide_out_kernel
            <<<wide_blocks((int64_t) n * 8 * (c.H / 128)), 128,
               4 * 128 * sizeof(float), stream>>>
            (c.c_down, c.out, c.rmap, c.rw, dn_svh, n, c.H);
    if (ev) cudaEventRecord(ev[4], stream);
}

// ---------------------------------------------------------------------------
// Argument checks (host metadata only: no sync, legal during capture)

static WideCall wide_check_call
(
    const at::Tensor& hidden_state, const at::Tensor& output_state,
    const at::Tensor& row_map, const at::Tensor& row_weights,
    const at::Tensor& slot_tabs,
    const at::Tensor& a_had, const at::Tensor& c_up,
    const at::Tensor& d_in, const at::Tensor& c_down,
    int64_t bits, int64_t n_slots, bool guarded, bool zero_output,
    double act_limit
)
{
    TORCH_CHECK_DTYPE(hidden_state, kHalf);
    TORCH_CHECK_DIM(hidden_state, 2);
    TORCH_CHECK_DTYPE(output_state, kFloat);
    TORCH_CHECK_DIM(output_state, 2);
    TORCH_CHECK_DTYPE(row_map, kInt);
    TORCH_CHECK_DTYPE(row_weights, kFloat);
    TORCH_CHECK_DTYPE(slot_tabs, kLong);
    TORCH_CHECK_DTYPE(a_had, kHalf);
    TORCH_CHECK_DTYPE(c_up, kHalf);
    TORCH_CHECK_DTYPE(d_in, kHalf);
    TORCH_CHECK_DTYPE(c_down, kHalf);
    TORCH_CHECK(hidden_state.is_contiguous() && output_state.is_contiguous()
                && row_map.is_contiguous() && row_weights.is_contiguous()
                && slot_tabs.is_contiguous() && a_had.is_contiguous()
                && c_up.is_contiguous() && d_in.is_contiguous()
                && c_down.is_contiguous(), "decode wave wide: contiguous tensors");
    const int64_t T = hidden_state.size(0);
    const int64_t H = hidden_state.size(1);
    TORCH_CHECK(c_up.dim() == 3 && a_had.dim() == 3 && d_in.dim() == 3
                && c_down.dim() == 3, "decode wave wide: scratch (slots,8,dim)");
    const int64_t I = c_up.size(2);
    TORCH_CHECK(wide_geom_of(H, I) >= 0,
                "decode wave wide: H=6144 with I=2048 (whole expert), I=512 "
                "(TP4 slice), or I=256 (TP8 slice); got H=", H, " I=", I);
    TORCH_CHECK(output_state.size(0) == T && output_state.size(1) == H,
                "decode wave wide: output (T,H)");
    TORCH_CHECK(row_map.dim() == 2 && row_map.size(1) == 8
                && row_weights.dim() == 2 && row_weights.size(1) == 8
                && row_weights.size(0) == row_map.size(0),
                "decode wave wide: row_map / row_weights (n_cap,8)");
    const int64_t n_cap = row_map.size(0);
    TORCH_CHECK(slot_tabs.numel() == 9 * n_cap,
                "decode wave wide: slot_tabs holds 9 * n_cap addresses");
    TORCH_CHECK(n_slots >= 1 && n_slots <= n_cap,
                "decode wave wide: n_slots in [1, n_cap]");
    TORCH_CHECK(a_had.size(0) >= 2 * n_slots && a_had.size(1) == 8
                && a_had.size(2) == H, "decode wave wide: a_had (>=2n,8,H)");
    TORCH_CHECK(c_up.size(0) >= 2 * n_slots && c_up.size(1) == 8,
                "decode wave wide: c_up (>=2n,8,I)");
    TORCH_CHECK(d_in.size(0) >= n_slots && d_in.size(1) == 8
                && d_in.size(2) == I, "decode wave wide: d_in (>=n,8,I)");
    TORCH_CHECK(c_down.size(0) >= n_slots && c_down.size(1) == 8
                && c_down.size(2) == H, "decode wave wide: c_down (>=n,8,H)");
    WideSet* ws = wide_set(bits, H, I, guarded);
    TORCH_CHECK(ws && ws->state == 1,
                "decode wave wide: no canon pair for K=", bits, " H=", H,
                " I=", I, guarded ? " guarded" : " plain", " (",
                ws ? ws->note : std::string("unsupported geometry / K"),
                "; VLLM_MOE_W2_EXL3_WAVE_WIDE_CUBIN_DIR)");

    WideCall c;
    c.x = (const half*) hidden_state.data_ptr();
    c.out = (float*) output_state.data_ptr();
    c.rmap = (const int*) row_map.data_ptr();
    c.rw = (const float*) row_weights.data_ptr();
    c.stab = (const int64_t*) slot_tabs.data_ptr();
    c.n_cap = (size_t) n_cap;
    c.a_had = (half*) a_had.data_ptr();
    c.c_up = (half*) c_up.data_ptr();
    c.d_in = (half*) d_in.data_ptr();
    c.c_down = (half*) c_down.data_ptr();
    c.T = (int) T; c.H = (int) H; c.I = (int) I; c.n = (int) n_slots;
    c.guarded = guarded ? 1 : 0;
    c.zero_out = zero_output ? 1 : 0;
    c.dn_block = (I == 512 || I == 256) ? 256u : 512u;
    c.dn_groups = (unsigned) (H / 32);
    c.act_limit = (float) act_limit;
    c.f_up = ws->up;
    c.f_dn = ws->dn;
    if (guarded && I == 512 && wide_cm_enabled() && n_slots >= wide_cm_min_slots())
    {
        CUfunction f_cm = wide_dn_cm(*ws, (int) bits);
        if (f_cm) { c.f_dn = f_cm; c.dn_groups = 12u; c.dn_block = 512u; }
    }
    return c;
}

static WideBuild wide_check_build
(
    const at::Tensor& topk_ids, const at::Tensor& topk_weights,
    const at::Tensor& ptab,
    const at::Tensor& row_map, const at::Tensor& row_weights,
    const at::Tensor& slot_tabs, const at::Tensor& n_live, int64_t anchor
)
{
    TORCH_CHECK(topk_ids.dim() == 2 && topk_weights.dim() == 2
                && topk_ids.size(0) == topk_weights.size(0)
                && topk_ids.size(1) == topk_weights.size(1),
                "wide slots: topk_ids / topk_weights (T,k)");
    TORCH_CHECK(topk_ids.dtype() == at::kLong || topk_ids.dtype() == at::kInt,
                "wide slots: topk_ids int64 or int32");
    TORCH_CHECK(topk_weights.dtype() == at::kFloat
                || topk_weights.dtype() == at::kHalf,
                "wide slots: topk_weights float32 or half");
    TORCH_CHECK_DTYPE(ptab, kLong);
    TORCH_CHECK(ptab.dim() == 2 && ptab.size(0) == 9, "wide slots: ptab (9,E)");
    TORCH_CHECK_DTYPE(row_map, kInt);
    TORCH_CHECK_DTYPE(row_weights, kFloat);
    TORCH_CHECK_DTYPE(slot_tabs, kLong);
    TORCH_CHECK_DTYPE(n_live, kInt);
    TORCH_CHECK(topk_ids.is_contiguous() && topk_weights.is_contiguous()
                && ptab.is_contiguous() && row_map.is_contiguous()
                && row_weights.is_contiguous() && slot_tabs.is_contiguous()
                && n_live.is_contiguous(), "wide slots: contiguous tensors");
    const int64_t T = topk_ids.size(0), k = topk_ids.size(1);
    const int64_t E = ptab.size(1);
    TORCH_CHECK(T >= 1 && T <= WIDE_MAX_TOKENS,
                "wide slots: 1 <= T <= ", WIDE_MAX_TOKENS, " token rows, got ", T);
    TORCH_CHECK(E >= 1 && E <= WIDE_MAX_EXPERTS && k >= 1 && k <= E,
                "wide slots: experts / top-k out of range");
    TORCH_CHECK(row_map.dim() == 2 && row_map.size(1) == 8
                && row_weights.dim() == 2 && row_weights.size(1) == 8
                && row_weights.size(0) == row_map.size(0),
                "wide slots: row_map / row_weights (n_cap,8)");
    const int64_t n_cap = row_map.size(0);
    TORCH_CHECK(n_cap >= 1 && slot_tabs.numel() == 9 * n_cap,
                "wide slots: slot_tabs holds 9 * n_cap addresses");
    TORCH_CHECK(n_live.numel() >= 2, "wide slots: n_live (2,) int32");
    TORCH_CHECK(anchor >= 0 && anchor < E, "wide slots: anchor expert");

    WideBuild b;
    b.ids = (const void*) topk_ids.data_ptr();
    b.wts = (const void*) topk_weights.data_ptr();
    b.ptab = (const int64_t*) ptab.data_ptr();
    b.rmap = (int*) row_map.data_ptr();
    b.rw = (float*) row_weights.data_ptr();
    b.stab = (int64_t*) slot_tabs.data_ptr();
    b.n_live = (int*) n_live.data_ptr();
    b.T = (int) T; b.k = (int) k; b.E = (int) E; b.n_cap = (int) n_cap;
    b.ids32 = topk_ids.dtype() == at::kInt ? 1 : 0;
    b.wts16 = topk_weights.dtype() == at::kHalf ? 1 : 0;
    b.anchor = (int) anchor;
    return b;
}

// ---------------------------------------------------------------------------

void exl3_wave_wide_build_slots
(
    const at::Tensor& topk_ids, const at::Tensor& topk_weights,
    const at::Tensor& ptab,
    const at::Tensor& row_map, const at::Tensor& row_weights,
    const at::Tensor& slot_tabs, const at::Tensor& n_live, int64_t anchor
)
{
    const at::cuda::OptionalCUDAGuard device_guard(topk_ids.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const WideBuild b = wide_check_build(topk_ids, topk_weights, ptab, row_map,
                                         row_weights, slot_tabs, n_live, anchor);
    wide_launch_build(stream, b);
    cuda_check(cudaPeekAtLastError());
}

void exl3_decode_wave_wide
(
    const at::Tensor& hidden_state, const at::Tensor& output_state,
    const at::Tensor& row_map, const at::Tensor& row_weights,
    const at::Tensor& slot_tabs,
    const at::Tensor& a_had, const at::Tensor& c_up,
    const at::Tensor& d_in, const at::Tensor& c_down,
    int64_t bits, int64_t n_slots, bool guarded, bool zero_output,
    double act_limit
)
{
    const at::cuda::OptionalCUDAGuard device_guard(hidden_state.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const WideCall c = wide_check_call(
        hidden_state, output_state, row_map, row_weights, slot_tabs,
        a_had, c_up, d_in, c_down, bits, n_slots, guarded, zero_output,
        act_limit);
    wide_launch_layer(stream, c, 31, nullptr);
    cuda_check(cudaPeekAtLastError());
}

void exl3_decode_wave_wide_topk
(
    const at::Tensor& hidden_state, const at::Tensor& output_state,
    const at::Tensor& topk_ids, const at::Tensor& topk_weights,
    const at::Tensor& ptab,
    const at::Tensor& row_map, const at::Tensor& row_weights,
    const at::Tensor& slot_tabs, const at::Tensor& n_live,
    const at::Tensor& a_had, const at::Tensor& c_up,
    const at::Tensor& d_in, const at::Tensor& c_down,
    int64_t bits, int64_t anchor, bool zero_output, double act_limit
)
{
    const at::cuda::OptionalCUDAGuard device_guard(hidden_state.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const WideBuild b = wide_check_build(topk_ids, topk_weights, ptab, row_map,
                                         row_weights, slot_tabs, n_live, anchor);
    const WideCall c = wide_check_call(
        hidden_state, output_state, row_map, row_weights, slot_tabs,
        a_had, c_up, d_in, c_down, bits, row_map.size(0), true, zero_output,
        act_limit);
    TORCH_CHECK(topk_ids.size(0) == hidden_state.size(0),
                "decode wave wide: topk rows == hidden rows");
    wide_launch_build(stream, b);
    wide_launch_layer(stream, c, 31, nullptr);
    cuda_check(cudaPeekAtLastError());
}

// TWO K IN A LAYER: gate / up at `bits`, down at `bits_down` (GLM-5.3 mixes:
// down_proj carries most of an expert layer's error with a third of its
// bytes). The SAME six launches as exl3_decode_wave_wide_topk above; the
// gate / up canon is the one of the registry's set of `bits`, the down canon
// the one of the set of `bits_down`. A set is still a PAIR by name: both
// files of both K must be in the cubin directory. Scratch, slot tables and
// grids do not depend on K. bits_down == bits is exl3_decode_wave_wide_topk.
void exl3_decode_wave_wide_topk_k2
(
    const at::Tensor& hidden_state, const at::Tensor& output_state,
    const at::Tensor& topk_ids, const at::Tensor& topk_weights,
    const at::Tensor& ptab,
    const at::Tensor& row_map, const at::Tensor& row_weights,
    const at::Tensor& slot_tabs, const at::Tensor& n_live,
    const at::Tensor& a_had, const at::Tensor& c_up,
    const at::Tensor& d_in, const at::Tensor& c_down,
    int64_t bits, int64_t bits_down, int64_t anchor, bool zero_output,
    double act_limit
)
{
    const at::cuda::OptionalCUDAGuard device_guard(hidden_state.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const WideBuild b = wide_check_build(topk_ids, topk_weights, ptab, row_map,
                                         row_weights, slot_tabs, n_live, anchor);
    WideCall c = wide_check_call(
        hidden_state, output_state, row_map, row_weights, slot_tabs,
        a_had, c_up, d_in, c_down, bits, row_map.size(0), true, zero_output,
        act_limit);
    TORCH_CHECK(topk_ids.size(0) == hidden_state.size(0),
                "decode wave wide: topk rows == hidden rows");
    if (bits_down != bits)
    {
        WideSet* wd = wide_set(bits_down, hidden_state.size(1), c_up.size(2), true);
        TORCH_CHECK(wd && wd->state == 1,
                    "decode wave wide: no canon pair for the down K=", bits_down,
                    " H=", hidden_state.size(1), " I=", c_up.size(2), " guarded (",
                    wd ? wd->note : std::string("unsupported geometry / K"),
                    "; VLLM_MOE_W2_EXL3_WAVE_WIDE_CUBIN_DIR)");
        c.f_dn = wd->dn;
    }
    wide_launch_build(stream, b);
    wide_launch_layer(stream, c, 31, nullptr);
    cuda_check(cudaPeekAtLastError());
}

std::vector<double> exl3_decode_wave_wide_bench
(
    const at::Tensor& hidden_state, const at::Tensor& output_state,
    const c10::optional<at::Tensor>& topk_ids,
    const c10::optional<at::Tensor>& topk_weights,
    const c10::optional<at::Tensor>& ptab_sets,
    const c10::optional<at::Tensor>& slot_tab_sets,
    const at::Tensor& row_map, const at::Tensor& row_weights,
    const at::Tensor& slot_tabs, const at::Tensor& n_live,
    const at::Tensor& a_had, const at::Tensor& c_up,
    const at::Tensor& d_in, const at::Tensor& c_down,
    int64_t bits, int64_t n_slots, bool guarded, bool zero_output,
    double act_limit, int64_t anchor,
    int64_t iters, int64_t window_every, int64_t phases
)
{
    const at::cuda::OptionalCUDAGuard device_guard(hidden_state.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(iters >= 1, "wide bench: iters");
    WideCall c = wide_check_call(
        hidden_state, output_state, row_map, row_weights, slot_tabs,
        a_had, c_up, d_in, c_down, bits, n_slots, guarded, zero_output,
        act_limit);
    const bool build = topk_ids.has_value();
    const size_t n_cap = c.n_cap;
    int64_t S = 0;
    WideBuild b{};
    const int64_t* ptab0 = nullptr;
    const int64_t* stab0 = nullptr;
    size_t ptab_stride = 0;
    if (build)
    {
        TORCH_CHECK(topk_weights.has_value() && ptab_sets.has_value(),
                    "wide bench: builder mode needs topk_weights and ptab_sets");
        const at::Tensor& ps = ptab_sets.value();
        TORCH_CHECK(ps.dim() == 3 && ps.size(1) == 9 && ps.is_contiguous(),
                    "wide bench: ptab_sets (S,9,E)");
        S = ps.size(0);
        b = wide_check_build(topk_ids.value(), topk_weights.value(), ps[0],
                             row_map, row_weights, slot_tabs, n_live, anchor);
        ptab0 = (const int64_t*) ps.data_ptr();
        ptab_stride = (size_t) 9 * (size_t) ps.size(2);
    }
    else
    {
        TORCH_CHECK(slot_tab_sets.has_value(),
                    "wide bench: prebuilt mode needs slot_tab_sets");
        const at::Tensor& ss = slot_tab_sets.value();
        TORCH_CHECK(ss.dim() == 2 && ss.size(1) == (int64_t) (9 * n_cap)
                    && ss.dtype() == at::kLong && ss.is_contiguous(),
                    "wide bench: slot_tab_sets (S, 9*n_cap) int64");
        S = ss.size(0);
        stab0 = (const int64_t*) ss.data_ptr();
    }
    TORCH_CHECK(S >= 1, "wide bench: at least one table set");

    cudaEvent_t ev_t0, ev_t1;
    cudaEventCreate(&ev_t0);
    cudaEventCreate(&ev_t1);
    const int nwin = window_every > 0
        ? (int) ((iters + window_every - 1) / window_every) : 0;
    std::vector<cudaEvent_t> tev(7 * (size_t) nwin);
    for (auto& e : tev) cudaEventCreate(&e);

    cudaEventRecord(ev_t0, stream);
    for (int64_t it = 0; it < iters; ++it)
    {
        const size_t set = (size_t) (it % S);
        const bool win = nwin > 0 && (it % window_every) == 0;
        cudaEvent_t* ev = win ? &tev[7 * (size_t) (it / window_every)] : nullptr;
        if (ev) cudaEventRecord(ev[0], stream);
        if (build)
        {
            b.ptab = ptab0 + set * ptab_stride;
            if (phases & 32) wide_launch_build(stream, b);
        }
        else
            c.stab = stab0 + set * 9 * n_cap;
        if (ev) cudaEventRecord(ev[1], stream);
        wide_launch_layer(stream, c, (int) phases, ev ? ev + 2 : nullptr);
    }
    cudaEventRecord(ev_t1, stream);
    cudaEventSynchronize(ev_t1);
    cuda_check(cudaPeekAtLastError());

    float total_ms = 0.f;
    cudaEventElapsedTime(&total_ms, ev_t0, ev_t1);
    std::vector<double> res = { (double) total_ms, (double) nwin,
                                0, 0, 0, 0, 0, 0 };
    for (int i = 0; i < nwin; ++i)
        for (int p = 0; p < 6; ++p)
        {
            float m = 0.f;
            cudaEventElapsedTime(&m, tev[7 * (size_t) i + p],
                                 tev[7 * (size_t) i + p + 1]);
            res[2 + p] += m;
        }
    for (auto& e : tev) cudaEventDestroy(e);
    cudaEventDestroy(ev_t0);
    cudaEventDestroy(ev_t1);
    return res;
}
