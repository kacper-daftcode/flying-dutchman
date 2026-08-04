#include "exl3_moe_instances.cuh"
#include "../exl3_moe_kernel.cuh"

fp_exl3_moe_kernel exl3_moe_kernel_k2_n128_cb0() { return exl3_moe_kernel<2, 128, 0>; }
fp_exl3_moe_kernel exl3_moe_kernel_k2_n256_cb0() { return exl3_moe_kernel<2, 256, 0>; }
