; ============================================================================
; tests/native_nv23_m4.asm - Host ELF64 shared library harness for Navi 23 M4
;
; Exports SysV x86-64 functions from:
;   - drivers/amd_navi23/navi23_smu.inc  (SMU v11.0.8 & THM helpers)
;   - drivers/amd_navi23/navi23_hal.inc  (HAL allocators, RSRC1/2, launch IB)
; ============================================================================

bits 64
default rel

%include "drivers/amd_navi23/navi23_regs.inc"
%include "drivers/amd_navi23/navi23_m2_regs.inc"
%include "drivers/amd_navi23/navi23_m3_regs.inc"
%include "drivers/amd_navi23/navi23_m4_regs.inc"

section .text
global nv23_thm_decode_temp_c
global nv23_smu_encode_clk_arg
global nv23_smu_resp_ok
global nv23_hal_ctx_init
global nv23_hal_alloc_ctx
global nv23_hal_sys_va_to_cpu
global nv23_hal_encode_rsrc1
global nv23_hal_encode_rsrc2
global nv23_hal_fill_launch_ctx
global nv23_hal_patch_launch

%include "drivers/amd_navi23/navi23_mec.inc"
%include "drivers/amd_navi23/navi23_smu.inc"
%include "drivers/amd_navi23/navi23_hal.inc"
