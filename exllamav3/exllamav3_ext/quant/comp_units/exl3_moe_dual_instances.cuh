#pragma once

#include "../exl3_moe_common.cuh"
#include "../exl3_moe_dual_kernel.cuh"

typedef void (*fp_exl3_moe_dual_kernel) (EXL3_MOE_DUAL_KERNEL_ARGS);

// The fleet's pack-v3 serving pair: base (2,2,1) 3INST + delta (2,2,3) MUL1.
// Further plan pairs get instances when a pack format needs them.
fp_exl3_moe_dual_kernel exl3_moe_dual_kernel_b221cb0_d223cb2_n128();
fp_exl3_moe_dual_kernel exl3_moe_dual_kernel_b221cb0_d223cb2_n256();
