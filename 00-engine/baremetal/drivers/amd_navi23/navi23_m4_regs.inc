; ============================================================================
; drivers/amd_navi23/navi23_m4_regs.inc - Navi 23 SMU v11.0.8, THM, and HAL
;
; Sources (torvalds/linux drivers/gpu/drm/amd/):
;   include/asic_reg/mp/mp_11_0_2_offset.h
;   include/asic_reg/thm/thm_11_0_2_{offset,sh_mask}.h
;   pm/swsmu/inc/pmfw_if/smu_v11_0_7_ppsmc.h
;   pm/swsmu/inc/pmfw_if/smu11_driver_if_sienna_cichlid.h
;   pm/swsmu/smu11/smu_v11_0.c
;
; All *_OFF constants are dword offsets relative to IP_DISCOVERY base[0].
; ============================================================================

%ifndef NAVI23_M4_REGS_INC
%define NAVI23_M4_REGS_INC

; ----------------------------------------------------------------------------
; MP1 SMU v11.0.8 mailbox registers (MP1 base[0] = 0x16000)
; ----------------------------------------------------------------------------
%define MP1_C2PMSG_66_OFF               0x0282  ; SMU message ID
%define MP1_C2PMSG_82_OFF               0x0292  ; SMU argument / return value
%define MP1_C2PMSG_90_OFF               0x029a  ; SMU response status (write 0 before send)

; PPSMC response codes (smu_v11_0_7_ppsmc.h)
%define PPSMC_RESULT_OK                 0x01
%define PPSMC_RESULT_FAILED             0xff
%define PPSMC_RESULT_UNKNOWN_CMD        0xfe
%define PPSMC_RESULT_REJECTED_PREREQ    0xfd
%define PPSMC_RESULT_REJECTED_BUSY      0xfc

; PPSMC message IDs (smu_v11_0_7_ppsmc.h, Navi 23 / Dimgrey Cavefish)
%define PPSMC_MSG_TEST_MESSAGE          0x01
%define PPSMC_MSG_GET_SMU_VERSION       0x02
%define PPSMC_MSG_GET_DRIVER_IF_VER     0x03
%define PPSMC_MSG_SET_SOFT_MIN_BY_FREQ  0x19
%define PPSMC_MSG_SET_SOFT_MAX_BY_FREQ  0x1a
%define PPSMC_MSG_SET_HARD_MIN_BY_FREQ  0x1b
%define PPSMC_MSG_SET_HARD_MAX_BY_FREQ  0x1c
%define PPSMC_MSG_GET_MIN_DPM_FREQ      0x1d
%define PPSMC_MSG_GET_MAX_DPM_FREQ      0x1e
%define PPSMC_MSG_ALLOW_GFXOFF          0x28
%define PPSMC_MSG_DISALLOW_GFXOFF       0x29

; Clock IDs (PPCLK_e in smu11_driver_if_sienna_cichlid.h)
%define PPCLK_GFXCLK                    0
%define PPCLK_SOCCLK                    1
%define PPCLK_UCLK                      2
%define PPCLK_FCLK                      3

; ----------------------------------------------------------------------------
; THM v11.0.8 thermal sensor (THM base[0] = 0x16600)
; ----------------------------------------------------------------------------
%define THM_CG_MULT_THERMAL_STATUS_OFF  0x005f
%define THM_CTF_TEMP_SHIFT              9
%define THM_CTF_TEMP_MASK               0x000001ff

; ----------------------------------------------------------------------------
; Navi 23 HAL constants and structs (hal/gpu_ops.inc)
; ----------------------------------------------------------------------------
; Patchable dword indices inside the 44-dword IB emitted by nv23_hal_fill_launch:
;   [0..7]   ACQUIRE_MEM (8 dw)
;   [8..43]  nv23_pm4_fill_dispatch (36 dw):
;              +24 -> dword 32 = COMPUTE_NUM_THREAD_X (followed by Y, Z)
;              +32 -> dword 40 = DISPATCH_DIRECT.dim_x (followed by Y, Z, init)
%define NV23_LAUNCH_DW                  44
%define NV23_LAUNCH_THREADS_X           32
%define NV23_LAUNCH_GRID_X              40

; HAL allocator flags (matching hal/gpu_ops.inc and polaris_hal.inc)
%define NV23_ALLOC_VRAM                 0
%define NV23_ALLOC_COHERENT             2

; SDMA chunk size for hal dma_copy (2 MiB per SDMA_OP_COPY packet, < 4 MiB hw cap)
%define NV23_SDMA_MAX_CHUNK             0x00200000

; Struct NV23_HAL_CTX (128 bytes)
%define HAL_VRAM_BASE                   0x00    ; dq base MC VA of allocatable VRAM
%define HAL_VRAM_CUR                    0x08    ; dq current bump pointer
%define HAL_VRAM_LIMIT                  0x10    ; dq exclusive end MC VA
%define HAL_SYS_VA_BASE                 0x18    ; dq base GART VA of coherent sysmem pool
%define HAL_SYS_VA_CUR                  0x20    ; dq current sysmem GART VA bump ptr
%define HAL_SYS_VA_LIMIT                0x28    ; dq exclusive end GART VA
%define HAL_SYS_CPU_BASE                0x30    ; dq CPU virtual base of sysmem pool
%define HAL_GC_BASE0                    0x38    ; dd GC base[0] dword offset (0x1260)
%define HAL_READY                       0x3c    ; dd 1 when initialized
%define HAL_SDMA_SEQ                    0x40    ; dq monotonic SDMA fence counter
%define HAL_MEC_SEQ                     0x48    ; dq monotonic MEC compute fence counter
%define HAL_TELEM_TEMP_C                0x50    ; dd die temp in Celsius
%define HAL_TELEM_SMU_VER               0x54    ; dd packed SMU firmware version
%define HAL_TELEM_GFXCLK_MIN            0x58    ; dd GFXCLK min DPM MHz
%define HAL_TELEM_GFXCLK_MAX            0x5c    ; dd GFXCLK max DPM MHz
%define HAL_TELEM_UCLK_MAX              0x60    ; dd UCLK max DPM MHz
%define HAL_TELEM_VRAM_TOTAL_MB         0x64    ; dd total VRAM MiB
%define HAL_TELEM_VRAM_USED_MB          0x68    ; dd allocated VRAM MiB
%define HAL_TELEM_GFXOFF_DIS            0x6c    ; dd 1 if GFXOFF disabled
%define HAL_CTX_SIZE                    0x80

%endif
