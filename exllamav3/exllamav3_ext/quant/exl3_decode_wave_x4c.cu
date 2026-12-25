#include <cuda_fp16.h>
#include <cuda.h>
#include "exl3_decode_wave_x4c.cuh"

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
// x4c prefill route (see exl3_decode_wave_x4c.cuh). The stage kernels are the
// ones of kit/layer_wide_x4_wrap.cu (agent prefill-k3) with the plain slice
// order of the column-split canons (its rot_kind 2); the stage arithmetic is
// hadamard_inner.cuh, unchanged. Driver API via dlopen: the house pattern of
// the SASS cubin loaders (exl3_decode_wave_m8.cu, exl3_decode_wave_wide.cu).

static CUresult (*px_cuModuleLoad)(CUmodule*, const char*) = nullptr;
static CUresult (*px_cuModuleGetFunction)(CUfunction*, CUmodule,
                                          const char*) = nullptr;
static CUresult (*px_cuLaunchKernel)(CUfunction, unsigned, unsigned, unsigned,
                                     unsigned, unsigned, unsigned, unsigned,
                                     CUstream, void**, void**) = nullptr;
static CUresult (*px_cuGetErrorString)(CUresult, const char**) = nullptr;

static bool x4c_drv_open()
{
    void* h = dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);
    if (!h) return false;
    px_cuModuleLoad = (decltype(px_cuModuleLoad)) dlsym(h, "cuModuleLoad");
    px_cuModuleGetFunction =
        (decltype(px_cuModuleGetFunction)) dlsym(h, "cuModuleGetFunction");
    px_cuLaunchKernel =
        (decltype(px_cuLaunchKernel)) dlsym(h, "cuLaunchKernel");
    px_cuGetErrorString =
        (decltype(px_cuGetErrorString)) dlsym(h, "cuGetErrorString");
    return px_cuModuleLoad && px_cuModuleGetFunction && px_cuLaunchKernel
        && px_cuGetErrorString;
}

static void x4c_drv_check(CUresult r, const char* what)
{
    if (r != CUDA_SUCCESS)
    {
        const char* s = nullptr;
        if (px_cuGetErrorString) px_cuGetErrorString(r, &s);
        TORCH_CHECK(false, "decode wave x4c driver API: ", what, ": ",
                    s ? s : "?");
    }
}

// ---------------------------------------------------------------------------
// Canon registry: [bits - 3][geometry]. Lazy, cached verdict; any failure =>
// unavailable, never throws. The structure tag of the file names ("x4c", or
// "x4cf" = the same ABI with the fold epilogue) is read once from
// VLLM_MOE_W2_EXL3_X4C_STRUCT (default x4c).

#define X4C_BITS_LO 3
#define X4C_BITS_HI 6
#define X4C_GEOMS 3                  // 0: I = 2048 (whole expert), 1: I = 512 (TP4 slice), 2: I = 256 (TP8 slice)

struct X4cSet
{
    CUfunction up = nullptr;
    CUfunction dn = nullptr;
    int state = -1;                  // -1 unknown, 0 unavailable, 1 loaded
    std::string note;
};

static X4cSet x4c_sets[X4C_BITS_HI - X4C_BITS_LO + 1][X4C_GEOMS];
static bool x4c_drv_ready = false;

static inline int x4c_geom_of(int64_t size_h, int64_t size_i)
{
    if (size_h != 6144) return -1;
    if (size_i == 2048) return 0;
    if (size_i == 512) return 1;
    if (size_i == 256) return 2;
    return -1;
}

static inline const char* x4c_l2_policy_tag()
{
    const char* pol = std::getenv("VLLM_MOE_W2_EXL3_L2_POLICY");
    if (pol && (std::string(pol) == "evict_normal" || std::string(pol) == "l2norm"))
        return "l2norm";
    return "l2ef";
}

static bool x4c_load_pair(
    const char* dir,
    const std::string& up_file,
    const std::string& dn_file,
    const std::string& up_entry,
    const std::string& dn_entry,
    X4cSet& xs,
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
        if (px_cuModuleLoad(&mod, paths[i].c_str()) != CUDA_SUCCESS)
        { err = "cannot load " + paths[i]; return false; }
        if (px_cuModuleGetFunction(&fns[i], mod, entries[i].c_str()) != CUDA_SUCCESS)
        { err = "no entry " + entries[i] + " in " + paths[i]; return false; }
    }
    xs.up = fns[0];
    xs.dn = fns[1];
    xs.note = std::string("loaded ") + dir + "/{" + up_file + "," + dn_file + "}";
    return true;
}

static bool x4c_try_load(X4cSet& xs, int bits, int geom)
{
    const char* dir = std::getenv("VLLM_MOE_W2_EXL3_WAVE_WIDE_CUBIN_DIR");
    if (!dir || !dir[0]) dir = std::getenv("VLLM_MOE_W2_EXL3_WAVE_M8_CUBIN_DIR");
    if (!dir || !dir[0]) { xs.note = "no cubin directory in the environment"; return false; }
    const char* tag = std::getenv("VLLM_MOE_W2_EXL3_X4C_STRUCT");
    const std::string st = (tag && tag[0]) ? tag : "x4c";
    if (st != "x4c" && st != "x4cf") { xs.note = "VLLM_MOE_W2_EXL3_X4C_STRUCT must be x4c or x4cf"; return false; }
    if (!x4c_drv_ready) x4c_drv_ready = x4c_drv_open();
    if (!x4c_drv_ready) { xs.note = "libcuda.so.1 not bound"; return false; }
    cudaFree(nullptr);   // bind the primary context on this thread
    const std::string k = std::to_string(bits);
    const std::string up_suffix = geom == 1 ? "_n512" : (geom == 2 ? "_n256" : "");
    const std::string dn_suffix = geom == 1 ? "_k512_n6144" : (geom == 2 ? "_k256_n6144" : "_n6144");
    const std::string up_file = "uk" + k + "_m16" + st + "_k6144" + up_suffix + ".cubin";
    const std::string dn_file = "dk" + k + "_m16" + st + dn_suffix + ".cubin";
    const std::string up_entry = "exl3_wave_uk" + k + "cb2";
    const std::string dn_entry = "exl3_wave_dk" + k + "cb2";
    std::string err_primary;
    if (x4c_load_pair(dir, up_file, dn_file, up_entry, dn_entry, xs, err_primary))
        return true;

    // Fallback for directories emitted by gen_glm54_exl3_sass.py (--mode moe-x4c,
    // TP4/TP8 slices, entry symbol == cubin stem).
    if (geom == 1 || geom == 2)
    {
        const std::string n_str = geom == 1 ? "512" : "256";
        const std::string pol = x4c_l2_policy_tag();
        const std::string up_entry_g = "glm54_moe_x4c_uk" + k + "_k6144_n" + n_str + "_" + pol;
        const std::string dn_entry_g = "glm54_moe_x4c_dk" + k + "_k" + n_str + "_n6144_" + pol;
        std::string err_fallback;
        if (x4c_load_pair(dir, up_entry_g + ".cubin", dn_entry_g + ".cubin",
                          up_entry_g, dn_entry_g, xs, err_fallback))
            return true;
        xs.note = err_primary + " (fallback: " + err_fallback + ")";
        return false;
    }

    xs.note = err_primary;
    return false;
}

static X4cSet* x4c_set(int64_t bits, int64_t size_h, int64_t size_i)
{
    const int geom = x4c_geom_of(size_h, size_i);
    if (geom < 0 || bits < X4C_BITS_LO || bits > X4C_BITS_HI) return nullptr;
    X4cSet& xs = x4c_sets[bits - X4C_BITS_LO][geom];
    if (xs.state < 0)
        xs.state = x4c_try_load(xs, (int) bits, geom) ? 1 : 0;
    return &xs;
}

bool exl3_wave_x4c_available(int64_t bits, int64_t size_h, int64_t size_i)
{
    X4cSet* xs = x4c_set(bits, size_h, size_i);
    return xs && xs->state == 1;
}

std::string exl3_wave_x4c_describe()
{
    std::string s;
    for (int b = X4C_BITS_LO; b <= X4C_BITS_HI; ++b)
        for (int g = 0; g < X4C_GEOMS; ++g)
        {
            const X4cSet& xs = x4c_sets[b - X4C_BITS_LO][g];
            if (xs.state < 0) continue;
            s += "K=" + std::to_string(b)
               + (g == 0 ? " I=2048" : (g == 1 ? " I=512" : " I=256")) + ": "
               + (xs.state == 1 ? "" : "UNAVAILABLE: ") + xs.note + "\n";
        }
    return s.empty() ? "no x4c canon set probed yet\n" : s;
}

// ---------------------------------------------------------------------------
// store of one 128-chunk of the row pair {r8, r8+8} of a slab into the plain
// x4c A layout [slot][slab 4][slice][lane 32][16 B]

static __device__ __forceinline__ void x4c_store_pairs
(
    half* __restrict__ dst, const int c128, const int r8,
    const half* __restrict__ s0, const half* __restrict__ s1
)
{
    const int lane = threadIdx.x % 32;
    const int sl = lane >> 2;
    const int cq = lane & 3;
    const int S = c128 * 8 + sl;
    const uint32_t* q0 = (const uint32_t*) s0;
    const uint32_t* q1 = (const uint32_t*) s1;
    uint4 v;
    v.x = q0[sl * 8 + cq];
    v.y = q1[sl * 8 + cq];
    v.z = q0[sl * 8 + cq + 4];
    v.w = q1[sl * 8 + cq + 4];
    ((uint4*) (dst + ((size_t) S * 32 + (r8 * 4 + cq)) * 8))[0] = v;
}

// Launch 1: gather + input Hadamard (suh) -> a16x4

__global__ __launch_bounds__(128)
static void x4c_stage_in_kernel
(
    const half* __restrict__ xs,              // (T, K)
    const int* __restrict__ row_map,          // (c, 64)
    const uintptr_t* __restrict__ suh_ptrs,   // (2c,)
    half* __restrict__ a16x4,                 // (2c, 4, K/16, 256)
    const int n_slots, const int size_k
)
{
    __shared__ half sm[4 * 2 * 128];
    const int chunks = size_k / 128;
    const int slices = size_k / 16;
    const int total = n_slots * 4 * 8 * chunks;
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
                (xs + (size_t) tok_lo * size_k + off, s0, suh + off, 0.088388347648f);
        else
        {
            ((uint32_t*) s0)[lane] = 0u;
            ((uint32_t*) s0)[lane + 32] = 0u;
        }
        if (tok_hi >= 0)
            had_hf_r_128_inner<true, false>
                (xs + (size_t) tok_hi * size_k + off, s1, suh + off, 0.088388347648f);
        else
        {
            ((uint32_t*) s1)[lane] = 0u;
            ((uint32_t*) s1)[lane + 32] = 0u;
        }
        __syncwarp();
        x4c_store_pairs(a16x4 + ((size_t) slot * 4 + slab) * slices * 256, c128, r8, s0, s1);
    }
}

// Launch 3: silu(g) * u, down input Hadamard (suh_d) -> di16x4

__global__ __launch_bounds__(128)
static void x4c_act_kernel
(
    const half* __restrict__ c_up,            // (2c, 64, I)
    half* __restrict__ di16x4,                // (c, 4, I/16, 256)
    const uintptr_t* __restrict__ up_svh,     // (2c,)
    const uintptr_t* __restrict__ dn_suh,     // (c,)
    const int n, const int size_i, const float act_limit
)
{
    __shared__ half sm[4 * 2 * 128];
    const int chunks = size_i / 128;
    const int slices = size_i / 16;
    const int total = n * 4 * 8 * chunks;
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
        x4c_store_pairs(di16x4 + ((size_t) e * 4 + slab) * slices * 256, c128, r8, s0, s1);
    }
}

// Launch 5: down output Hadamard (svh_d) * routing weight, atomic scatter

__global__ __launch_bounds__(128)
static void x4c_out_kernel
(
    const half* __restrict__ c_down,          // (c, 64, H)
    float* __restrict__ out,                  // (T, H)
    const int* __restrict__ row_map,          // (c, 64)
    const half* __restrict__ row_w,           // (c, 64)
    const uintptr_t* __restrict__ dn_svh,     // (c,)
    const int n, const int size_h
)
{
    const int chunks = size_h / 128;
    const int total = n * 64 * chunks;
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

void exl3_decode_wave_x4c_layer
(
    const at::Tensor& hidden_state,
    const at::Tensor& output_state,
    const at::Tensor& row_map,
    const at::Tensor& row_weights,
    const at::Tensor& up_tr,
    const at::Tensor& up_suh,
    const at::Tensor& up_svh,
    const at::Tensor& dn_tr,
    const at::Tensor& dn_suh,
    const at::Tensor& dn_svh,
    const at::Tensor& a16x4,
    const at::Tensor& c_up,
    const at::Tensor& di16x4,
    const at::Tensor& c_down,
    int64_t bits,
    int64_t chunk,
    double act_limit
)
{
    const at::cuda::OptionalCUDAGuard device_guard(hidden_state.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const int n = (int) row_map.size(0);
    const int T = (int) hidden_state.size(0);
    const int H = (int) hidden_state.size(1);
    const int I = (int) c_up.size(2);
    const int cap = (int) c_down.size(0);
    const int c = chunk > 0 ? (int) chunk : n;
    if (n == 0) return;
    TORCH_CHECK(hidden_state.scalar_type() == at::kHalf && output_state.scalar_type() == at::kFloat
                && row_map.scalar_type() == at::kInt && row_weights.scalar_type() == at::kHalf,
                "x4c: dtypes (x half, out float32, row_map int32, row_weights half)");
    TORCH_CHECK(hidden_state.is_contiguous() && output_state.is_contiguous() && row_map.is_contiguous()
                && row_weights.is_contiguous(), "x4c: contiguous tensors");
    TORCH_CHECK(output_state.size(0) == T && output_state.size(1) == H, "x4c: output (T, H)");
    TORCH_CHECK(row_map.size(1) == 64 && row_weights.size(0) == n && row_weights.size(1) == 64,
                "x4c: row_map / row_weights (n, 64)");
    TORCH_CHECK(H % 128 == 0 && I % 128 == 0, "x4c: 128-boundaries");
    TORCH_CHECK(cap >= (c < n ? c : n), "x4c: work buffers smaller than one chunk");
    TORCH_CHECK(a16x4.numel() >= (int64_t) 2 * cap * 4 * (H / 16) * 256, "x4c: a16x4 (2c, 4, H/16, 256)");
    TORCH_CHECK(c_up.size(0) >= 2 * cap && c_up.size(1) == 64, "x4c: c_up (2c, 64, I)");
    TORCH_CHECK(di16x4.numel() >= (int64_t) cap * 4 * (I / 16) * 256, "x4c: di16x4 (c, 4, I/16, 256)");
    TORCH_CHECK(c_down.size(1) == 64 && c_down.size(2) == H, "x4c: c_down (c, 64, H)");
    TORCH_CHECK(a16x4.scalar_type() == at::kHalf && c_up.scalar_type() == at::kHalf
                && di16x4.scalar_type() == at::kHalf && c_down.scalar_type() == at::kHalf, "x4c: half scratch");
    TORCH_CHECK(up_tr.numel() == 2 * n && up_suh.numel() == 2 * n && up_svh.numel() == 2 * n
                && dn_tr.numel() == n && dn_suh.numel() == n && dn_svh.numel() == n, "x4c: tables");
    TORCH_CHECK(up_tr.scalar_type() == at::kLong && dn_tr.scalar_type() == at::kLong
                && up_suh.scalar_type() == at::kLong && up_svh.scalar_type() == at::kLong
                && dn_suh.scalar_type() == at::kLong && dn_svh.scalar_type() == at::kLong, "x4c: int64 tables");

    X4cSet* set = x4c_set(bits, H, I);
    TORCH_CHECK(set && set->state == 1, "x4c: no canon pair for K=", bits, " H=", H, " I=", I, ": ",
                set ? set->note : std::string("unsupported geometry"));
    const unsigned up_groups = (unsigned) (I / 128);     // CTAs per up slot
    const unsigned dn_groups = (unsigned) (H / 128);     // CTAs per down slot

    const half* x = (const half*) hidden_state.data_ptr();
    float* out = (float*) output_state.data_ptr();
    const int* rmap0 = (const int*) row_map.data_ptr();
    const half* rw0 = (const half*) row_weights.data_ptr();
    const uintptr_t* up_tr0 = (const uintptr_t*) up_tr.data_ptr();
    const uintptr_t* up_suh0 = (const uintptr_t*) up_suh.data_ptr();
    const uintptr_t* up_svh0 = (const uintptr_t*) up_svh.data_ptr();
    const uintptr_t* dn_tr0 = (const uintptr_t*) dn_tr.data_ptr();
    const uintptr_t* dn_suh0 = (const uintptr_t*) dn_suh.data_ptr();
    const uintptr_t* dn_svh0 = (const uintptr_t*) dn_svh.data_ptr();
    half* a_p = (half*) a16x4.data_ptr();
    half* cu_p = (half*) c_up.data_ptr();
    half* di_p = (half*) di16x4.data_ptr();
    half* cd_p = (half*) c_down.data_ptr();

    for (int s0 = 0; s0 < n; s0 += c)
    {
        const int cnt = (n - s0) < c ? (n - s0) : c;
        const uintptr_t* u_tr = up_tr0 + 2 * (size_t) s0;
        const uintptr_t* d_tr = dn_tr0 + s0;
        const int* rmap = rmap0 + (size_t) s0 * 64;
        const half* rw = rw0 + (size_t) s0 * 64;
        {
            const int64_t tasks = (int64_t) 2 * cnt * 4 * 8 * (H / 128);
            x4c_stage_in_kernel<<<(int) CEIL_DIVIDE(tasks, 4), 128, 0, stream>>>
                (x, rmap, up_suh0 + 2 * (size_t) s0, a_p, 2 * cnt, H);
        }
        {
            void* args[] = { (void*) &u_tr, (void*) &a_p, (void*) &cu_p, (void*) &rmap };
            x4c_drv_check(px_cuLaunchKernel(set->up, (unsigned) (2 * cnt) * up_groups, 1, 1, 512, 1, 1, 0,
                                            (CUstream) stream, args, nullptr), "up canon");
        }
        {
            const int64_t tasks = (int64_t) cnt * 4 * 8 * (I / 128);
            x4c_act_kernel<<<(int) CEIL_DIVIDE(tasks, 4), 128, 0, stream>>>
                (cu_p, di_p, up_svh0 + 2 * (size_t) s0, dn_suh0 + s0, cnt, I, (float) act_limit);
        }
        {
            void* args[] = { (void*) &d_tr, (void*) &di_p, (void*) &cd_p, (void*) &rmap };
            x4c_drv_check(px_cuLaunchKernel(set->dn, (unsigned) cnt * dn_groups, 1, 1, 512, 1, 1, 0,
                                            (CUstream) stream, args, nullptr), "down canon");
        }
        {
            const int64_t tasks = (int64_t) cnt * 64 * (H / 128);
            x4c_out_kernel<<<(int) CEIL_DIVIDE(tasks, 4), 128, 4 * 128 * sizeof(float), stream>>>
                (cd_p, out, rmap, rw, dn_svh0 + s0, cnt, H);
        }
    }
    cuda_check(cudaPeekAtLastError());
}

// ---------------------------------------------------------------------------
// TWO K IN A LAYER: gate / up at `bits`, down at `bits_down`. A copy of
// exl3_decode_wave_x4c_layer above with ONE difference: the down canon is
// the one of the registry's set of `bits_down` (the x4c pairs of BOTH K must
// be in the cubin directory). The same five launches per launch set; A
// layout, scratch and grids do not depend on K. bits_down == bits is
// exl3_decode_wave_x4c_layer.

void exl3_decode_wave_x4c_layer_k2
(
    const at::Tensor& hidden_state,
    const at::Tensor& output_state,
    const at::Tensor& row_map,
    const at::Tensor& row_weights,
    const at::Tensor& up_tr,
    const at::Tensor& up_suh,
    const at::Tensor& up_svh,
    const at::Tensor& dn_tr,
    const at::Tensor& dn_suh,
    const at::Tensor& dn_svh,
    const at::Tensor& a16x4,
    const at::Tensor& c_up,
    const at::Tensor& di16x4,
    const at::Tensor& c_down,
    int64_t bits,
    int64_t bits_down,
    int64_t chunk,
    double act_limit
)
{
    const at::cuda::OptionalCUDAGuard device_guard(hidden_state.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const int n = (int) row_map.size(0);
    const int T = (int) hidden_state.size(0);
    const int H = (int) hidden_state.size(1);
    const int I = (int) c_up.size(2);
    const int cap = (int) c_down.size(0);
    const int c = chunk > 0 ? (int) chunk : n;
    if (n == 0) return;
    TORCH_CHECK(hidden_state.scalar_type() == at::kHalf && output_state.scalar_type() == at::kFloat
                && row_map.scalar_type() == at::kInt && row_weights.scalar_type() == at::kHalf,
                "x4c: dtypes (x half, out float32, row_map int32, row_weights half)");
    TORCH_CHECK(hidden_state.is_contiguous() && output_state.is_contiguous() && row_map.is_contiguous()
                && row_weights.is_contiguous(), "x4c: contiguous tensors");
    TORCH_CHECK(output_state.size(0) == T && output_state.size(1) == H, "x4c: output (T, H)");
    TORCH_CHECK(row_map.size(1) == 64 && row_weights.size(0) == n && row_weights.size(1) == 64,
                "x4c: row_map / row_weights (n, 64)");
    TORCH_CHECK(H % 128 == 0 && I % 128 == 0, "x4c: 128-boundaries");
    TORCH_CHECK(cap >= (c < n ? c : n), "x4c: work buffers smaller than one chunk");
    TORCH_CHECK(a16x4.numel() >= (int64_t) 2 * cap * 4 * (H / 16) * 256, "x4c: a16x4 (2c, 4, H/16, 256)");
    TORCH_CHECK(c_up.size(0) >= 2 * cap && c_up.size(1) == 64, "x4c: c_up (2c, 64, I)");
    TORCH_CHECK(di16x4.numel() >= (int64_t) cap * 4 * (I / 16) * 256, "x4c: di16x4 (c, 4, I/16, 256)");
    TORCH_CHECK(c_down.size(1) == 64 && c_down.size(2) == H, "x4c: c_down (c, 64, H)");
    TORCH_CHECK(a16x4.scalar_type() == at::kHalf && c_up.scalar_type() == at::kHalf
                && di16x4.scalar_type() == at::kHalf && c_down.scalar_type() == at::kHalf, "x4c: half scratch");
    TORCH_CHECK(up_tr.numel() == 2 * n && up_suh.numel() == 2 * n && up_svh.numel() == 2 * n
                && dn_tr.numel() == n && dn_suh.numel() == n && dn_svh.numel() == n, "x4c: tables");
    TORCH_CHECK(up_tr.scalar_type() == at::kLong && dn_tr.scalar_type() == at::kLong
                && up_suh.scalar_type() == at::kLong && up_svh.scalar_type() == at::kLong
                && dn_suh.scalar_type() == at::kLong && dn_svh.scalar_type() == at::kLong, "x4c: int64 tables");

    X4cSet* set = x4c_set(bits, H, I);
    TORCH_CHECK(set && set->state == 1, "x4c: no canon pair for K=", bits, " H=", H, " I=", I, ": ",
                set ? set->note : std::string("unsupported geometry"));
    X4cSet* set_d = x4c_set(bits_down, H, I);
    TORCH_CHECK(set_d && set_d->state == 1, "x4c: no canon pair for the down K=", bits_down, " H=", H, " I=", I, ": ",
                set_d ? set_d->note : std::string("unsupported geometry"));
    const unsigned up_groups = (unsigned) (I / 128);     // CTAs per up slot
    const unsigned dn_groups = (unsigned) (H / 128);     // CTAs per down slot

    const half* x = (const half*) hidden_state.data_ptr();
    float* out = (float*) output_state.data_ptr();
    const int* rmap0 = (const int*) row_map.data_ptr();
    const half* rw0 = (const half*) row_weights.data_ptr();
    const uintptr_t* up_tr0 = (const uintptr_t*) up_tr.data_ptr();
    const uintptr_t* up_suh0 = (const uintptr_t*) up_suh.data_ptr();
    const uintptr_t* up_svh0 = (const uintptr_t*) up_svh.data_ptr();
    const uintptr_t* dn_tr0 = (const uintptr_t*) dn_tr.data_ptr();
    const uintptr_t* dn_suh0 = (const uintptr_t*) dn_suh.data_ptr();
    const uintptr_t* dn_svh0 = (const uintptr_t*) dn_svh.data_ptr();
    half* a_p = (half*) a16x4.data_ptr();
    half* cu_p = (half*) c_up.data_ptr();
    half* di_p = (half*) di16x4.data_ptr();
    half* cd_p = (half*) c_down.data_ptr();

    for (int s0 = 0; s0 < n; s0 += c)
    {
        const int cnt = (n - s0) < c ? (n - s0) : c;
        const uintptr_t* u_tr = up_tr0 + 2 * (size_t) s0;
        const uintptr_t* d_tr = dn_tr0 + s0;
        const int* rmap = rmap0 + (size_t) s0 * 64;
        const half* rw = rw0 + (size_t) s0 * 64;
        {
            const int64_t tasks = (int64_t) 2 * cnt * 4 * 8 * (H / 128);
            x4c_stage_in_kernel<<<(int) CEIL_DIVIDE(tasks, 4), 128, 0, stream>>>
                (x, rmap, up_suh0 + 2 * (size_t) s0, a_p, 2 * cnt, H);
        }
        {
            void* args[] = { (void*) &u_tr, (void*) &a_p, (void*) &cu_p, (void*) &rmap };
            x4c_drv_check(px_cuLaunchKernel(set->up, (unsigned) (2 * cnt) * up_groups, 1, 1, 512, 1, 1, 0,
                                            (CUstream) stream, args, nullptr), "up canon");
        }
        {
            const int64_t tasks = (int64_t) cnt * 4 * 8 * (I / 128);
            x4c_act_kernel<<<(int) CEIL_DIVIDE(tasks, 4), 128, 0, stream>>>
                (cu_p, di_p, up_svh0 + 2 * (size_t) s0, dn_suh0 + s0, cnt, I, (float) act_limit);
        }
        {
            void* args[] = { (void*) &d_tr, (void*) &di_p, (void*) &cd_p, (void*) &rmap };
            x4c_drv_check(px_cuLaunchKernel(set_d->dn, (unsigned) cnt * dn_groups, 1, 1, 512, 1, 1, 0,
                                            (CUstream) stream, args, nullptr), "down canon");
        }
        {
            const int64_t tasks = (int64_t) cnt * 64 * (H / 128);
            x4c_out_kernel<<<(int) CEIL_DIVIDE(tasks, 4), 128, 4 * 128 * sizeof(float), stream>>>
                (cd_p, out, rmap, rw, dn_svh0 + s0, cnt, H);
        }
    }
    cuda_check(cudaPeekAtLastError());
}
