#pragma once

#include <ATen/Tensor.h>

// Dual-plan (base + delta) fused MoE FFN, pack-v3 serving. Streams sum
// pre-activation (unified semantics); experts with a null entry in the
// delta gate trellis table run single-plan at no extra cost. Only plan
// pairs with compiled instances are accepted (currently base (2,2,1)
// 3INST + delta (2,2,3) MUL1).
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
);
