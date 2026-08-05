#include <cuda_fp16.h>
#include "exl3_moe_dual.cuh"

#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include "../util.h"
#include "../util.cuh"
#include "exl3_devctx.cuh"
#include "exl3_moe_common.cuh"
#include "comp_units/exl3_moe_dual_instances.cuh"
#include <set>

// exl3_moe_max_concurrency applies to the dual kernel too: same group
// geometry, same buffer indexing (the dual just carries twice the buffers).

static std::set<void*> moe_dual_kernel_attr_set[MAX_DEVICES] = {};

void exl3_moe_dual
(
    const at::Tensor& hidden_state,
    const at::Tensor& output_state,
    const at::Tensor& expert_count,
    const at::Tensor& token_sorted,
    const at::Tensor& weight_sorted,

    const at::Tensor& temp_state_g,
    const at::Tensor& temp_state_u,
    const at::Tensor& temp_state_g2,
    const at::Tensor& temp_state_u2,
    const at::Tensor& temp_intermediate_g,
    const at::Tensor& temp_intermediate_u,
    const at::Tensor& temp_intermediate_g2,
    const at::Tensor& temp_intermediate_u2,

    const int act_function,

    const int K_gate,
    const int K_up,
    const int K_down,
    const int K_gate2,
    const int K_up2,
    const int K_down2,

    const at::Tensor& gate_ptrs_trellis,
    const at::Tensor& gate_ptrs_suh,
    const at::Tensor& gate_ptrs_svh,
    const at::Tensor& up_ptrs_trellis,
    const at::Tensor& up_ptrs_suh,
    const at::Tensor& up_ptrs_svh,
    const at::Tensor& down_ptrs_trellis,
    const at::Tensor& down_ptrs_suh,
    const at::Tensor& down_ptrs_svh,

    const at::Tensor& gate2_ptrs_trellis,
    const at::Tensor& gate2_ptrs_suh,
    const at::Tensor& gate2_ptrs_svh,
    const at::Tensor& up2_ptrs_trellis,
    const at::Tensor& up2_ptrs_suh,
    const at::Tensor& up2_ptrs_svh,
    const at::Tensor& down2_ptrs_trellis,
    const at::Tensor& down2_ptrs_suh,
    const at::Tensor& down2_ptrs_svh,

    const bool base_mcg,
    const bool base_mul1,
    const bool delta_mcg,
    const bool delta_mul1,

    const float act_limit,
    const int num_active
)
{
    const at::cuda::OptionalCUDAGuard device_guard(hidden_state.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    if (num_active == 0) return;

    TORCH_CHECK_DTYPE(hidden_state, kHalf);
    TORCH_CHECK_DIM(hidden_state, 2);
    int bsz = (int) hidden_state.size(0);
    int hidden_dim = (int) hidden_state.size(1);

    TORCH_CHECK_DTYPE(output_state, kFloat);
    TORCH_CHECK_SHAPES_FULL(output_state, hidden_state);

    TORCH_CHECK_DTYPE(expert_count, kLong);
    TORCH_CHECK_DIM(expert_count, 1);
    int num_experts = (int) expert_count.size(0) - 1;

    TORCH_CHECK_DTYPE(token_sorted, kLong);
    TORCH_CHECK_DIM(token_sorted, 1);
    TORCH_CHECK_SHAPES_FULL(token_sorted, weight_sorted);
    int num_experts_per_tok = (int) (token_sorted.size(0) / bsz);

    TORCH_CHECK_DTYPE(temp_state_g, kHalf);
    TORCH_CHECK_DIM(temp_state_g, 3);
    TORCH_CHECK_SHAPES(temp_state_g, 2, hidden_state, 1, 1);
    TORCH_CHECK_SHAPES_FULL(temp_state_g, temp_state_u);
    TORCH_CHECK_SHAPES_FULL(temp_state_g, temp_state_g2);
    TORCH_CHECK_SHAPES_FULL(temp_state_g, temp_state_u2);
    int max_tokens_per_expert = (int) temp_state_g.size(1);
    int concurrency = (int) temp_state_g.size(0);

    TORCH_CHECK_DTYPE(temp_intermediate_g, kHalf);
    TORCH_CHECK_DIM(temp_intermediate_g, 3);
    TORCH_CHECK_SHAPES_FULL(temp_intermediate_g, temp_intermediate_u);
    TORCH_CHECK_SHAPES_FULL(temp_intermediate_g, temp_intermediate_g2);
    TORCH_CHECK_SHAPES_FULL(temp_intermediate_g, temp_intermediate_u2);
    TORCH_CHECK_SHAPES(temp_intermediate_g, 1, temp_state_g, 1, 1);
    int intermediate_dim = (int) temp_intermediate_g.size(2);

    TORCH_CHECK(!(base_mcg && base_mul1), "MoE dual kernel: base stream sets both mcg and mul1");
    TORCH_CHECK(!(delta_mcg && delta_mul1), "MoE dual kernel: delta stream sets both mcg and mul1");
    const int cb_base = base_mcg ? 1 : (base_mul1 ? 2 : 0);
    const int cb_delta = delta_mcg ? 1 : (delta_mul1 ? 2 : 0);

    TORCH_CHECK(act_function != MOE_ACT_RELU2_NOGATE,
                "MoE dual kernel: non-gated activations are not supported");

    TORCH_CHECK_DIM(gate_ptrs_trellis, 1);
    TORCH_CHECK(gate_ptrs_trellis.size(0) == num_experts, "Number of gate tensors doesn't match num_experts");
    TORCH_CHECK_SHAPES_FULL(gate_ptrs_trellis, gate_ptrs_suh);
    TORCH_CHECK_SHAPES_FULL(gate_ptrs_trellis, gate_ptrs_svh);
    TORCH_CHECK_SHAPES_FULL(gate_ptrs_trellis, up_ptrs_trellis);
    TORCH_CHECK_SHAPES_FULL(gate_ptrs_trellis, up_ptrs_suh);
    TORCH_CHECK_SHAPES_FULL(gate_ptrs_trellis, up_ptrs_svh);
    TORCH_CHECK_SHAPES_FULL(gate_ptrs_trellis, down_ptrs_trellis);
    TORCH_CHECK_SHAPES_FULL(gate_ptrs_trellis, down_ptrs_suh);
    TORCH_CHECK_SHAPES_FULL(gate_ptrs_trellis, down_ptrs_svh);
    TORCH_CHECK_SHAPES_FULL(gate_ptrs_trellis, gate2_ptrs_trellis);
    TORCH_CHECK_SHAPES_FULL(gate_ptrs_trellis, gate2_ptrs_suh);
    TORCH_CHECK_SHAPES_FULL(gate_ptrs_trellis, gate2_ptrs_svh);
    TORCH_CHECK_SHAPES_FULL(gate_ptrs_trellis, up2_ptrs_trellis);
    TORCH_CHECK_SHAPES_FULL(gate_ptrs_trellis, up2_ptrs_suh);
    TORCH_CHECK_SHAPES_FULL(gate_ptrs_trellis, up2_ptrs_svh);
    TORCH_CHECK_SHAPES_FULL(gate_ptrs_trellis, down2_ptrs_trellis);
    TORCH_CHECK_SHAPES_FULL(gate_ptrs_trellis, down2_ptrs_suh);
    TORCH_CHECK_SHAPES_FULL(gate_ptrs_trellis, down2_ptrs_svh);

    // Instance selection: only compiled plan pairs are legal
    fp_exl3_moe_dual_kernel kernel = nullptr;
    int N_off = (hidden_dim % 256 == 0 && intermediate_dim % 256 == 0) ? 1 : 0;
    if (K_gate == 2 && K_up == 2 && K_down == 1 && cb_base == 0 &&
        K_gate2 == 2 && K_up2 == 2 && K_down2 == 3 && cb_delta == 2)
    {
        kernel = N_off ? exl3_moe_dual_kernel_b221cb0_d223cb2_n256()
                       : exl3_moe_dual_kernel_b221cb0_d223cb2_n128();
    }
    TORCH_CHECK(kernel,
                "MoE dual kernel: no compiled instance for base (", K_gate, ",", K_up, ",", K_down,
                ") cb", cb_base, " + delta (", K_gate2, ",", K_up2, ",", K_down2, ") cb", cb_delta);

    // Device properties
    int device;
    cudaGetDevice(&device);
    int num_sms = DevCtx::instance().get_num_sms(device);
    int* locks = DevCtx::instance().get_locks(device);

    // Group geometry (same as the single-plan kernel)
    int block_dim = EXL3_GEMM_BASE_THREADS * MOE_TILESIZE_K / 16;
    TORCH_CHECK(concurrency * MOE_SMS_PER_EXPERT <= num_sms, "Concurrency too high for device num_sms");
    int num_groups = MIN(concurrency, MOE_MAX_GROUPS);
    int group_size = MOE_SMS_PER_EXPERT;
    if (num_active > 0)
    {
        num_groups = MIN(num_groups, num_active);
        group_size = MIN(num_sms / num_groups, MOE_MAX_SMS_PER_EXPERT);
    }
    // Lab knob: group-width geometry override for tuning (dutchman/kernels/lab)
    const char* gs_env = std::getenv("EXL3_MOE_GROUP_SIZE");
    if (gs_env && gs_env[0])
        group_size = MAX(MIN(MIN(atoi(gs_env), num_sms / num_groups), MOE_MAX_SMS_PER_EXPERT), 1);
    dim3 grid_dim(group_size, 1, num_groups);

    if (moe_dual_kernel_attr_set[device].find((void*) kernel) == moe_dual_kernel_attr_set[device].end())
    {
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_MAX);
        moe_dual_kernel_attr_set[device].insert((void*) kernel);
        cuda_check(cudaPeekAtLastError());
    }

    void* _hidden_state = hidden_state.data_ptr();
    void* _temp_state_g = temp_state_g.data_ptr();
    void* _temp_state_u = temp_state_u.data_ptr();
    void* _temp_state_g2 = temp_state_g2.data_ptr();
    void* _temp_state_u2 = temp_state_u2.data_ptr();
    void* _temp_intermediate_g = temp_intermediate_g.data_ptr();
    void* _temp_intermediate_u = temp_intermediate_u.data_ptr();
    void* _temp_intermediate_g2 = temp_intermediate_g2.data_ptr();
    void* _temp_intermediate_u2 = temp_intermediate_u2.data_ptr();
    void* _output_state = output_state.data_ptr();

    void* _gate_ptrs_trellis = gate_ptrs_trellis.data_ptr();
    void* _gate_ptrs_suh = gate_ptrs_suh.data_ptr();
    void* _gate_ptrs_svh = gate_ptrs_svh.data_ptr();
    void* _up_ptrs_trellis = up_ptrs_trellis.data_ptr();
    void* _up_ptrs_suh = up_ptrs_suh.data_ptr();
    void* _up_ptrs_svh = up_ptrs_svh.data_ptr();
    void* _down_ptrs_trellis = down_ptrs_trellis.data_ptr();
    void* _down_ptrs_suh = down_ptrs_suh.data_ptr();
    void* _down_ptrs_svh = down_ptrs_svh.data_ptr();

    void* _gate2_ptrs_trellis = gate2_ptrs_trellis.data_ptr();
    void* _gate2_ptrs_suh = gate2_ptrs_suh.data_ptr();
    void* _gate2_ptrs_svh = gate2_ptrs_svh.data_ptr();
    void* _up2_ptrs_trellis = up2_ptrs_trellis.data_ptr();
    void* _up2_ptrs_suh = up2_ptrs_suh.data_ptr();
    void* _up2_ptrs_svh = up2_ptrs_svh.data_ptr();
    void* _down2_ptrs_trellis = down2_ptrs_trellis.data_ptr();
    void* _down2_ptrs_suh = down2_ptrs_suh.data_ptr();
    void* _down2_ptrs_svh = down2_ptrs_svh.data_ptr();

    void* _expert_count = expert_count.data_ptr();
    void* _token_sorted = token_sorted.data_ptr();
    void* _weight_sorted = weight_sorted.data_ptr();

    void* kernelArgs[] =
    {
        &_hidden_state,
        &_temp_state_g,
        &_temp_state_u,
        &_temp_state_g2,
        &_temp_state_u2,
        &_temp_intermediate_g,
        &_temp_intermediate_u,
        &_temp_intermediate_g2,
        &_temp_intermediate_u2,
        &_output_state,
        &_gate_ptrs_trellis,
        &_gate_ptrs_suh,
        &_gate_ptrs_svh,
        &_up_ptrs_trellis,
        &_up_ptrs_suh,
        &_up_ptrs_svh,
        &_down_ptrs_trellis,
        &_down_ptrs_suh,
        &_down_ptrs_svh,
        &_gate2_ptrs_trellis,
        &_gate2_ptrs_suh,
        &_gate2_ptrs_svh,
        &_up2_ptrs_trellis,
        &_up2_ptrs_suh,
        &_up2_ptrs_svh,
        &_down2_ptrs_trellis,
        &_down2_ptrs_suh,
        &_down2_ptrs_svh,
        &_expert_count,
        &_token_sorted,
        &_weight_sorted,
        (void*) &hidden_dim,
        (void*) &intermediate_dim,
        (void*) &num_experts,
        (void*) &num_experts_per_tok,
        (void*) &max_tokens_per_expert,
        (void*) &num_groups,
        (void*) &act_limit,
        (void*) &act_function,
        (void*) &locks
    };

    cudaLaunchKernel
    (
        (void*) kernel,
        grid_dim,
        block_dim,
        kernelArgs,
        SMEM_MAX,
        stream
    );

    cuda_check(cudaPeekAtLastError());
}
