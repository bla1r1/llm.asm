; ============================================================================
; drivers/amd_navi23/navi23_m4.asm - Bare-Metal AMD Navi 23 M4 HAL + SMU +
;                                    4-Stage RDNA2 Kernel Smoke-Test
;
; Standalone UEFI Boot Services application (pure NASM, zero Linux, zero
; ExitBootServices, zero port I/O, zero direct PCI config writes):
;   B0-B6: Shared PCI/BAR0/BAR2/BAR5 + IP_DISCOVERY + FW (SOS/TA/SMC/RLC/MEC/
;          SDMA) + DMA/BM + GFXHUB/MMHUB GPUVM + PSP v11.0.12 (navi23_b0_b6.inc)
;   B7:    Shared SDMA0 v5.2 (RMW) + GFX10.3 MEC HQD (SH_MEM_CONFIG 64-bit)
;          via navi23_engines.inc + SMU v11.0.8 handshake (TestMessage,
;          GetSmuVersion, DisallowGfxOff)
;   B8:    Publish full 8-slot hal/gpu_ops.inc vtable (gpu_ops_table), update
;          standard HUD telemetry counters (hud_temp_c, hud_pstate_num,
;          hud_vram_total_mb, hud_vram_used_mb), and run a 4-stage synthetic
;          RDNA2 kernel smoke-test strictly through hal_call using real in-tree
;          gfx1032 kernels uploaded to VRAM:
;            1) rmsnorm_kernel.inc  (H=1024, 32 B LDS)
;            2) gemv_q8_kernel.inc  (512x1024 Q8_0-SoA Gate+Up)
;            3) swiglu_kernel.inc   (N=256)
;            4) argmax_kernel.inc   (N=256 -> winner index 173, 64 B LDS)
;   B9:    Clean teardown (SMU AllowGfxOff, HQD dequeue, SDMA0 halt, doorbell
;          off, PSP ring destroy, Bus Master off, unmap/free DMA)
;
; Test seams (never present in hardware images; rejected by nv23_m4_audit.py):
;   -DNV23_SIM        Simulated Navi 23 behind QEMU edu PCI device (1234:11e8).
;   -DNV23_M4_FAULT=N Fault injection N in SIM mode.
;   -DNV23_HOLD_S=N   Hold seconds before returning EFI_SUCCESS (default 10).
; ============================================================================

%include "efi_header.inc"
%ifdef NV23_MAP
[map symbols NV23_MAP]
%endif

%ifndef NV23_HOLD_S
%define NV23_HOLD_S 10
%endif
%ifdef NV23_SIM
%define NV23_SIM_ID 0x11e81234
%endif
%define NV23_STAGE_STR 'M4'
%define NV23_NEED_BAR2 1
%define NV23_NEED_BAR0_WR 1

%include "drivers/amd_navi23/navi23_regs.inc"
%include "drivers/amd_navi23/navi23_m2_regs.inc"
%include "drivers/amd_navi23/navi23_m3_regs.inc"
%include "drivers/amd_navi23/navi23_m4_regs.inc"
%include "../kernels/gfx1032/rdna2.inc"
%include "drivers/amd_navi23/navi23_efi_io.inc"

; ----------------------------------------------------------------------------
; hal_call: single HAL vtable indirect jump (verified by nv23_m4_audit.py).
;   Tail-calls r11 (loaded strictly from gpu_ops_table + GPU_OPS_*) preserving
;   rax and all SysV ABI argument registers with exact 16-byte stack alignment.
; ----------------------------------------------------------------------------
hal_call:
    jmp r11

%macro gpu_hal_call 1
    mov r11,[gpu_ops_table+%1]
    call hal_call
%endmacro

; M4 DMA arena extensions (1 MiB = 256 x 4 KiB pages)
%define DMA_OFF_SDMA0_RING              0x15000     ; 4 KiB SDMA0 ring (1024 dw)
%define DMA_OFF_SDMA0_WB                0x16000     ; 4 KiB (+0 RPTR, +40 WPTR, +80 FENCE)
%define DMA_OFF_MEC_MQD                 0x19000     ; 4 KiB (2 KiB v10_compute_mqd)
%define DMA_OFF_MEC_PQ                  0x1a000     ; 4 KiB MEC PQ ring (1024 dw)
%define DMA_OFF_MEC_EOP                 0x1b000     ; 4 KiB MEC EOP buffer
%define DMA_OFF_MEC_WB                  0x1c000     ; 4 KiB (+0 RPTR, +40 WPTR, +80 FENCE)
%define DMA_OFF_HAL_SYS                 0xa0000     ; 384 KiB (96 pages) HAL coherent pool
%define DMA_HAL_SYS_BYTES               0x60000     ; 96 * 4096 = 384 KiB

; M4 Context0 GART mappings
%define GART_VA_SDMA0_RING              0x00005000
%define GART_VA_SDMA0_RPTR              0x00006000
%define GART_VA_SDMA0_WPTR              0x00006040
%define GART_VA_SDMA0_FENCE             0x00006080
%define GART_VA_MEC_MQD                 0x00009000
%define GART_VA_MEC_PQ                  0x0000a000
%define GART_VA_MEC_EOP                 0x0000b000
%define GART_VA_MEC_RPTR                0x0000c000
%define GART_VA_MEC_WPTR                0x0000c040
%define GART_VA_MEC_FENCE               0x0000c080
%define GART_VA_HAL_SYS                 0x00180000  ; 384 KiB HAL coherent pool

; VRAM placements (relative to fb_mc_base)
%define VRAM_HAL_POOL_OFF               0x04000000  ; 64 MiB (HAL VRAM allocator base)
%define VRAM_TOP_RESERVE                0x00100000  ; Keep top 1 MiB (IP_DISCOVERY) untouched

; 4-stage RDNA2 kernel smoke-test dimensions
%define Q3_H                            1024        ; RMSNorm / GEMV K dimension
%define Q3_NFF                          256         ; SwiGLU / ArgMax width (256 gate + 256 up)
%define Q3_NGU                          (Q3_NFF * 2) ; 512 rows for Gate+Up Q8_0 GEMV
%define Q3_BLOCKS                       (Q3_H / 32) ; 32 Q8_0 blocks per row
%define Q3_WIN_TOKEN                    173         ; Deterministic argmax winner index
%define Q3_UPLOAD_CHUNK                 65536       ; 64 KiB DMA staging chunk
%define KD_OFF_LDS                      0x00
%define KD_OFF_RSRC1                    0x30

; Extra GART hook invoked inside step_b5_gpuvm (r12=dma_cpu, r13=dma_dev)
%macro NV23_EXTRA_GART_HOOK 0
    xor ebx,ebx
%%ctrl_lp:
    cmp ebx,10
    jae %%ctrl_done
    mov eax,ebx
    shl eax,12
    mov rdi,r12
    mov esi,GART_NUM_PAGES
    lea rdx,[rax+GART_VA_SDMA0_RING]
    lea rcx,[r13+DMA_OFF_SDMA0_RING]
    add rcx,rax
    mov r8,NV23_PTE_SYSMEM_RWX
    call nv23_gart_map
    test eax,eax
    jz .fail_vm
    inc ebx
    jmp %%ctrl_lp
%%ctrl_done:
    xor ebx,ebx
%%hal_lp:
    cmp ebx,DMA_HAL_SYS_BYTES/4096
    jae %%hal_done
    mov eax,ebx
    shl eax,12
    mov rdi,r12
    mov esi,GART_NUM_PAGES
    lea rdx,[rax+GART_VA_HAL_SYS]
    lea rcx,[r13+DMA_OFF_HAL_SYS]
    add rcx,rax
    mov r8,NV23_PTE_SYSMEM_RWX
    call nv23_gart_map
    test eax,eax
    jz .fail_vm
    inc ebx
    jmp %%hal_lp
%%hal_done:
%endmacro

; ----------------------------------------------------------------------------
; UEFI entry point (MS x64 ABI: rcx = ImageHandle, rdx = SystemTable)
; ----------------------------------------------------------------------------
entry:
    push rbx
    push rbp
    push rdi
    push rsi
    push r12
    push r13
    push r14
    push r15
    sub rsp,8
    cld

    mov [image_handle],rcx
    mov rax,[rdx+ST_CON_IN]
    mov [con_in],rax
    mov rax,[rdx+ST_CON_OUT]
    mov [con_out],rax
    mov rax,[rdx+ST_BOOT_SERVICES]
    mov [bs],rax

    mov rdi,[con_out]
    mov rax,[rdi+CON_OUT_CLEAR_SCREEN]
    call efi_call

    say k_banner
%ifdef NV23_SIM
    say k_sim_banner
%endif

    lea rax,[entry]
    cmp [data_page],rax
    je .relocated
    say k_reloc_err
    jmp .done_hold

.relocated:
    call run_m4

.done_hold:
    call hold_capture
    say k_exit_x0
    xor eax,eax
    add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rsi
    pop rdi
    pop rbp
    pop rbx
    ret

; ----------------------------------------------------------------------------
; Reusable driver modules (shared across M1-M4 and native tests)
; ----------------------------------------------------------------------------
%include "hal/gpu_ops.inc"
%include "drivers/amd_navi23/navi23_discovery.inc"
%include "drivers/amd_navi23/navi23_ucode.inc"
%include "drivers/amd_navi23/navi23_psp.inc"
%include "drivers/amd_navi23/navi23_gpuvm.inc"
%include "drivers/amd_navi23/navi23_sdma.inc"
%include "drivers/amd_navi23/navi23_mec.inc"
%include "drivers/amd_navi23/navi23_smu.inc"
%include "drivers/amd_navi23/navi23_hal.inc"
NV23_EFI_IO_HELPERS
%include "drivers/amd_navi23/navi23_b0_b6.inc"
%include "drivers/amd_navi23/navi23_engines.inc"
%include "drivers/amd_navi23/navi23_m4_qwen3.inc"
%ifdef NV23_SIM
%include "drivers/amd_navi23/navi23_m4_sim.inc"
%endif

; ----------------------------------------------------------------------------
; run_m4: Execute B0 -> B9 (always teardown on any B4-B8 failure)
; ----------------------------------------------------------------------------
run_m4:
    push rbx
    push r12
    sub rsp,8                           ; 16 + 8 = 24 B -> aligned

    mov byte [bm_enabled],0
    mov byte [dma_mapped],0
    mov byte [dma_alloced],0
    mov byte [psp_ring_up],0
    mov byte [db_aper_up],0
    mov byte [sdma_up],0
    mov byte [mec_up],0
    mov byte [gfxoff_dis],0

    call step_b0_pci
    test eax,eax
    jz .out

    call step_b1_mmio_pre
    test eax,eax
    jz .out

    call step_b2_discovery
    test eax,eax
    jz .out

    call step_b3_load_fw
    test eax,eax
    jz .out

    call step_b4_dma_bm
    test eax,eax
    jz .teardown

    call step_b5_gpuvm
    test eax,eax
    jz .teardown

    call step_b6_psp_boot
    test eax,eax
    jz .teardown

    call step_b7_engines_smu
    test eax,eax
    jz .teardown

    call step_b8_hal_qwen3
    test eax,eax
    jz .teardown

    call step_b9_teardown
    test eax,eax
    jz .out

    say k_m4_pass
    jmp .out

.teardown:
    call step_b9_teardown

.out:
    add rsp,8
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; Read-only data (code ends before gpu_pci_id_table)
; ----------------------------------------------------------------------------
align 8, db 0
%include "drivers/amd_navi23/pci_ids.inc"
NV23_B0_B6_RODATA

align 4, db 0
k_q3_f16_scales: dw 0x3000, 0x3400, 0xb400, 0x3800  ; 0.125, 0.25, -0.25, 0.5
k_q3_f32_scales: dd 0x3e000000, 0x3e800000, 0xbe800000, 0x3f000000
k_q3_eps_rms:   dd 0x3a83126f                       ; 1.0e-3f
k_q3_eps_gemv:  dd 0x3d4ccccd                       ; 5.0e-2f (<1e-5 rel on 6144)
k_f32_abs_mask: dd 0x7fffffff
k_f32_80:       dd 0x42a00000                       ; +80.0f
k_f32_neg80:    dd 0xc2a00000                       ; -80.0f

k_banner:       db 'NV23 M4: AMD Navi 23 HAL (gpu_ops.inc) + SMU v11.0.8 + 4-stage RDNA2 smoke-test',10,0
%ifdef NV23_SIM
k_sim_banner:   db 'NV23 M4 SIM: QEMU edu stand-in mode enabled (never for hardware)',10,0
%endif
k_b7_hdr:       db 'B7 SDMA0 v5.2 + MEC HQD + SMU v11.0.8 bring-up',10,0
k_b7_ok:        db 'B7 ok: SDMA0 + MEC HQD + SMU v11.0.8 ready (GFXOFF disabled).',10,0
k_fail_b7_sdma: db 'NV23 M4 FAIL step=B7 reason=sdma_init',10,0
k_fail_b7_mec:  db 'NV23 M4 FAIL step=B7 reason=mec_init',10,0
k_fail_b7_smu:  db 'NV23 M4 FAIL step=B7 reason=smu_init',10,0

k_b8_hdr:       db 'B8 HAL gpu_ops_table + 4-stage RDNA2 kernel smoke-test',10,0
k_b8_telem1:    db '  HAL telemetry: temp=',0
k_b8_telem2:    db ' C, GFXCLK ',0
k_b8_dots:      db '..',0
k_b8_telem3:    db ' MHz, UCLK max ',0
k_b8_mhz_nl:    db ' MHz',10,0
k_b8_s1_ok:     db '  Smoke Stage 1 (rmsnorm_kernel.inc): 1024/1024 matched CPU ref.',10,0
k_b8_s2_ok:     db '  Smoke Stage 2 (gemv_q8_kernel.inc): 512x1024 Q8_0 SoA matched CPU ref.',10,0
k_b8_s3_ok:     db '  Smoke Stage 3 (swiglu_kernel.inc): 256/256 matched CPU ref.',10,0
k_b8_s4_ok:     db '  Smoke Stage 4 (argmax_kernel.inc): argmax index=',0
k_b8_s4_tail:   db ' matched CPU ref.',10,0
k_b8_ok:        db 'B8 ok: HAL gpu_ops_table + 4-stage RDNA2 kernel smoke-test verified.',10,0
k_fail_b8_init: db 'NV23 M4 FAIL step=B8 reason=hal_init',10,0
k_fail_b8_telem: db 'NV23 M4 FAIL step=B8 reason=telemetry',10,0
k_fail_b8_alloc: db 'NV23 M4 FAIL step=B8 reason=hal_alloc',10,0
k_fail_b8_upload: db 'NV23 M4 FAIL step=B8 reason=hal_upload',10,0
k_fail_b8_submit: db 'NV23 M4 FAIL step=B8 reason=hal_submit_timeout',10,0
k_fail_b8_rms:  db 'NV23 M4 FAIL step=B8 reason=smoke_rmsnorm',10,0
k_fail_b8_gemv: db 'NV23 M4 FAIL step=B8 reason=smoke_gemv',10,0
k_fail_b8_swi:  db 'NV23 M4 FAIL step=B8 reason=smoke_swiglu',10,0
k_fail_b8_am:   db 'NV23 M4 FAIL step=B8 reason=smoke_argmax',10,0

k_b9_done:      db 'B9 teardown complete: GFXOFF restored, MEC HQD stopped, SDMA0 halted, PSP ring stopped, Bus Master off, DMA freed.',10,0
k_m4_pass:      db 'NV23 M4 PASS: HAL gpu_ops.inc + SMU v11.0.8 + 4-stage RDNA2 smoke-test verified',10,0

%ifdef NV23_SIM
NV23_M4_SIM_DATA
%endif

; ----------------------------------------------------------------------------
; PE32+ .reloc section
; ----------------------------------------------------------------------------
align 4096, db 0
reloc_page:
    dd data_page - image
    dd 12
    dw (10 << 12) | 0
    dw 0

; ----------------------------------------------------------------------------
; PE32+ .data + BSS section
; ----------------------------------------------------------------------------
align 4096, db 0
data_page:
    dq PREFERRED_BASE + entry - image
; Real in-tree RDNA2 (gfx1032) GPU ISA kernels placed in .data (not .text)
%include "../kernels/gfx1032/rmsnorm_kernel.inc"
%include "../kernels/gfx1032/gemv_q8_kernel.inc"
%include "../kernels/gfx1032/swiglu_kernel.inc"
%include "../kernels/gfx1032/argmax_kernel.inc"
data_end:

absolute data_end
NV23_B0_B6_BSS

alignb 8
expected_fence: resq 1
db_aper_up:     resb 1
sdma_up:        resb 1
mec_up:         resb 1
gfxoff_dis:     resb 1

; Shared HUD telemetry counters (per hal/gpu_ops.inc query_telemetry contract)
alignb 4
hud_temp_c:     resd 1
hud_pstate_num: resd 1
hud_vram_total_mb: resd 1
hud_vram_used_mb:  resd 1
smu_fw_ver:     resd 1

alignb 8
gpu_ops_table:  resq 8
hal_ctx:        resb HAL_CTX_SIZE
q3_stage_va:    resq 1
q3_stage_cpu:   resq 1
q3_ib_va:       resq 1
q3_ib_cpu:      resq 1
q3_karg_va:     resq 1
q3_karg_cpu:    resq 1
q3_x_va:        resq 1
q3_x_cpu:       resq 1
q3_wn_va:       resq 1
q3_wn_cpu:      resq 1
q3_xnorm_va:    resq 1
q3_xnorm_cpu:   resq 1
q3_gu_va:       resq 1
q3_gu_cpu:      resq 1
q3_h_va:        resq 1
q3_h_cpu:       resq 1
q3_am_va:       resq 1
q3_am_cpu:      resq 1
q3_code_rms:    resq 1
q3_code_gemv:   resq 1
q3_code_swiglu: resq 1
q3_code_argmax: resq 1
q3_wq_vram:     resq 1
q3_wd_vram:     resq 1
sdma0_ring:     resb SDMA_RING_STRUCT_SIZE
mec0_ring:      resb MEC_RING_STRUCT_SIZE
mqd_params:     resb MQDP_STRUCT_SIZE

%ifdef NV23_SIM
NV23_M4_SIM_BSS
%endif

alignb 4096
virtual_end:
