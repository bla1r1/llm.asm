; ============================================================================
; drivers/amd_navi23/navi23_m4_qwen3.inc - M4 SMU, HAL & 4-Stage Kernel Smoke
;
; Included by drivers/amd_navi23/navi23_m4.asm. Implements:
;   - B7: Shared SDMA0 v5.2 (RMW) + GFX10.3 MEC HQD (SH_MEM_CONFIG 64-bit)
;         via navi23_engines.inc + SMU v11.0.8 handshake
;   - Concrete hal/gpu_ops.inc vtable bindings (nv23_hal_publish + 8 ops,
;     updating shared hud_* counters and honoring 7-arg fill_launch contract)
;   - B8: Full 8-slot gpu_ops_table verification + 4-stage synthetic RDNA2
;         kernel smoke-test driven exclusively through hal_call:
;           1) rmsnorm_kernel.inc (H=1024, 32 B LDS)
;           2) gemv_q8_kernel.inc (512x1024 Q8_0-SoA Gate+Up)
;           3) swiglu_kernel.inc  (N=256)
;           4) argmax_kernel.inc  (N=256 -> winner index 173, 64 B LDS)
;   - B9: Clean teardown (SMU AllowGfxOff + navi23_engines_teardown +
;         NV23_TEARDOWN_COMMON)
; ============================================================================

; ----------------------------------------------------------------------------
; smu_send_msg(edi = PPSMC_MSG_*, esi = arg) -> eax (1 ok / 0 err), edx (out)
;   Sends one SMU v11.0.8 mailbox command over MP1 C2PMSG_66/82/90.
; ----------------------------------------------------------------------------
smu_send_msg:
    push rbx
    push r12
    push r13                            ; 3 pushes -> aligned
    mov r12d,edi                        ; msg
    mov r13d,esi                        ; arg

    ; Clear response register (C2PMSG_90 = 0)
    mov edi,NV23_SLOT_MP1
    xor esi,esi
    mov edx,MP1_C2PMSG_90_OFF
    xor ecx,ecx
    call ip_wr32
    test eax,eax
    jz .fail

    ; Write argument register (C2PMSG_82 = arg)
    mov edi,NV23_SLOT_MP1
    xor esi,esi
    mov edx,MP1_C2PMSG_82_OFF
    mov ecx,r13d
    call ip_wr32
    test eax,eax
    jz .fail

    ; Trigger message (C2PMSG_66 = msg)
    mov edi,NV23_SLOT_MP1
    xor esi,esi
    mov edx,MP1_C2PMSG_66_OFF
    mov ecx,r12d
    call ip_wr32
    test eax,eax
    jz .fail

    ; Bounded poll on C2PMSG_90 until nonzero (2000 x 500 us = 1 s)
    mov ebx,2000
.poll:
    mov edi,NV23_SLOT_MP1
    xor esi,esi
    mov edx,MP1_C2PMSG_90_OFF
    call ip_rd32
    test edx,edx
    jnz .fail
    test eax,eax
    jnz .got_resp
    mov edi,500
    boot_call BS_STALL
    dec ebx
    jnz .poll
    jmp .fail

.got_resp:
    mov edi,eax
    call nv23_smu_resp_ok
    test eax,eax
    jz .fail

    ; Read output argument from C2PMSG_82
    mov edi,NV23_SLOT_MP1
    xor esi,esi
    mov edx,MP1_C2PMSG_82_OFF
    call ip_rd32
    test edx,edx
    jnz .fail
    mov edx,eax
    mov eax,1
    jmp .out

.fail:
    xor eax,eax
    xor edx,edx
.out:
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; B7: Enable doorbell aperture, start SDMA0 + MEC HQD (via navi23_engines.inc),
;     and run SMU v11.0.8 handshake (TestMessage, GetSmuVersion, DisallowGfxOff)
; ----------------------------------------------------------------------------
step_b7_engines_smu:
    push rbx
    sub rsp,16                          ; 8 + 16 = 24 B -> 16-byte aligned

    say k_b7_hdr

    ; 1. Bring up NBIO BAR2 doorbells + SDMA0 v5.2 (full RMW)
    call nv23_sdma0_bringup
    test eax,eax
    jz .fail_sdma
    mov rax,[dma_cpu]
    add rax,DMA_OFF_SDMA0_WB + 0x80
    mov qword [rax],0

    ; 2. Bring up GFX10.3 MEC HQD (VMID 0 SH_MEM_CONFIG 64-bit + 50 us stall)
    call nv23_mec0_bringup
    test eax,eax
    jz .fail_mec
    mov rax,[dma_cpu]
    add rax,DMA_OFF_MEC_WB + 0x80
    mov qword [rax],0

    ; 3. SMU v11.0.8 handshake: TestMessage -> GetSmuVersion -> DisallowGfxOff
    mov edi,PPSMC_MSG_TEST_MESSAGE
    mov esi,0x11111111
    call smu_send_msg
    test eax,eax
    jz .fail_smu
    cmp edx,0x11111112
    jne .fail_smu

    mov edi,PPSMC_MSG_GET_SMU_VERSION
    xor esi,esi
    call smu_send_msg
    test eax,eax
    jz .fail_smu
    mov [smu_fw_ver],edx

    mov edi,PPSMC_MSG_DISALLOW_GFXOFF
    xor esi,esi
    call smu_send_msg
    test eax,eax
    jz .fail_smu
    mov byte [gfxoff_dis],1

    say k_b7_ok
    mov eax,1
    jmp .out

.fail_sdma:
    say k_fail_b7_sdma
    jmp .ret0
.fail_mec:
    say k_fail_b7_mec
    jmp .ret0
.fail_smu:
    say k_fail_b7_smu
.ret0:
    xor eax,eax
.out:
    add rsp,16
    pop rbx
    ret

; ============================================================================
; Concrete hal/gpu_ops.inc vtable implementation for AMD Navi 23
; ============================================================================
nv23_hal_publish:
    lea rdx,[gpu_ops_table]
    lea rax,[gpu_match_pci_id]
    mov [rdx+GPU_OPS_PROBE],rax
    lea rax,[nv23_hal_init]
    mov [rdx+GPU_OPS_INIT],rax
    lea rax,[nv23_hal_alloc]
    mov [rdx+GPU_OPS_ALLOC],rax
    lea rax,[nv23_hal_dma_copy]
    mov [rdx+GPU_OPS_DMA_COPY],rax
    lea rax,[nv23_hal_submit]
    mov [rdx+GPU_OPS_SUBMIT],rax
    lea rax,[nv23_hal_wait_u64]
    mov [rdx+GPU_OPS_WAIT_U64],rax
    lea rax,[nv23_hal_fill_launch]
    mov [rdx+GPU_OPS_FILL_LAUNCH],rax
    lea rax,[nv23_hal_query_telemetry]
    mov [rdx+GPU_OPS_TELEMETRY],rax
    ret

; +8: init_hw() -> eax = 1 ok / 0 fail
nv23_hal_init:
    mov eax,[hal_ctx+HAL_READY]
    ret

; +16: alloc(rdi = bytes, rsi = flags) -> rax = gpu_va (0 on OOM)
nv23_hal_alloc:
    mov edx,esi
    mov rsi,rdi
    lea rdi,[hal_ctx]
    jmp nv23_hal_alloc_ctx

; +24: dma_copy(rdi = dst_va, rsi = src_va, rdx = bytes) -> eax = 1 ok / 0 err
nv23_hal_dma_copy:
    push rbx
    push r12
    push r13
    push r14
    push r15                            ; 5 pushes -> aligned

    mov r12,rdi                         ; dst_va
    mov r13,rsi                         ; src_va
    mov r14,rdx                         ; bytes remaining
    test r14,r14
    jz .ok

    lea r15,[sdma0_ring]
.chunk_loop:
    test r14,r14
    jz .ok
    mov rbx,r14
    cmp rbx,NV23_SDMA_MAX_CHUNK
    jbe .sz_ok
    mov ebx,NV23_SDMA_MAX_CHUNK
.sz_ok:
    mov rdi,r15
    mov rsi,r13
    mov rdx,r12
    mov ecx,ebx
    call nv23_sdma_emit_copy_linear
    test eax,eax
    jnz .fail

    mov rax,[hal_ctx+HAL_SDMA_SEQ]
    inc rax
    mov [hal_ctx+HAL_SDMA_SEQ],rax

    mov rdi,r15
    mov rsi,GART_VA_SDMA0_FENCE
    mov rdx,rax
    call nv23_sdma_emit_fence64
    test eax,eax
    jnz .fail

    mov rdi,r15
    call nv23_sdma_commit_wptr
    mov edi,NV23_DB_SDMA0_IDX * 4
    mov rsi,rax
    call bar2_wr64
    test eax,eax
    jz .fail

    mov rdi,[dma_cpu]
    add rdi,DMA_OFF_SDMA0_WB + 0x80
    mov rsi,[hal_ctx+HAL_SDMA_SEQ]
    call nv23_hal_wait_u64
    test eax,eax
    jz .fail

    add r12,rbx
    add r13,rbx
    sub r14,rbx
    jmp .chunk_loop

.ok:
    mov eax,1
    jmp .out
.fail:
    xor eax,eax
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; +32: submit_compute(rdi = ib_va, rsi = dwords) -> rax = fence_seq (0 on err)
nv23_hal_submit:
    push rbx
    push r12
    sub rsp,8                           ; 16 + 8 = 24 -> aligned

    sfence
    lea r12,[mec0_ring]
    mov edx,esi
    mov rsi,rdi
    mov rdi,r12
    xor ecx,ecx                         ; vmid = 0
    call nv23_mec_ring_emit_ib
    test eax,eax
    jnz .fail

    mov rbx,[hal_ctx+HAL_MEC_SEQ]
    inc rbx
    mov [hal_ctx+HAL_MEC_SEQ],rbx

    mov rdi,r12
    mov rsi,GART_VA_MEC_FENCE
    mov rdx,rbx
    call nv23_mec_ring_emit_release_mem64
    test eax,eax
    jnz .fail

    mov rdi,r12
    call nv23_mec_commit_wptr
    mov edi,NV23_DB_MEC_RING0_IDX * 4
    mov rsi,rax
    call bar2_wr64
    test eax,eax
    jz .fail

    mov rax,rbx
    jmp .out
.fail:
    xor eax,eax
.out:
    add rsp,8
    pop r12
    pop rbx
    ret

; +40: wait_u64(rdi = cpu_ptr, rsi = target_val) -> eax = 1 ok / 0 timeout
nv23_hal_wait_u64:
    push rbx
    push r12
    push r13                            ; 3 pushes -> aligned
    mov r12,rdi
    mov r13,rsi
    mov ebx,2000                        ; 2000 x 500 us = 1 s bounded poll
.poll:
    lfence
    cmp [r12],r13
    jae .ok
    mov edi,500
    boot_call BS_STALL
    dec ebx
    jnz .poll
    xor eax,eax
    jmp .out
.ok:
    mov eax,1
.out:
    pop r13
    pop r12
    pop rbx
    ret

; +48: fill_launch(rdi=ib_cpu, rsi=code_va, rdx=code_sz, rcx=karg_va,
;                  r8d=rsrc1_or_vgprs, r9d=lds_bytes, r10=karg_cpu) -> eax = 44 (or -1)
; Matches hal/gpu_ops.inc 7-arg signature (r10=cbuf0_cpu accepted and preserved;
; GFX10.3 kernels read kernargs directly via GPU VA rcx in USER_DATA_0/1).
nv23_hal_fill_launch:
    mov rdx,rsi                         ; code_va
    mov rsi,rdi                         ; ib_cpu
    lea rdi,[hal_ctx]
    jmp nv23_hal_fill_launch_ctx

; +56: query_telemetry(rdi = flags) -> eax = 1 ok / 0 err
; Updates both hal_ctx telemetry fields AND shared HUD globals (hud_temp_c,
; hud_pstate_num, hud_vram_total_mb, hud_vram_used_mb) per hal/gpu_ops.inc.
nv23_hal_query_telemetry:
    push rbx
    sub rsp,16                          ; 8 + 16 = 24 -> aligned

    ; 1. Read die temperature from THM CG_MULT_THERMAL_STATUS
    mov edi,NV23_SLOT_THM
    xor esi,esi
    mov edx,THM_CG_MULT_THERMAL_STATUS_OFF
    call ip_rd32
    test edx,edx
    jnz .fail
    mov edi,eax
    call nv23_thm_decode_temp_c
    cmp eax,1
    jb .fail
    cmp eax,115
    ja .fail
    mov [hal_ctx+HAL_TELEM_TEMP_C],eax
    mov [hud_temp_c],eax

    ; 2. Query GFXCLK min/max and UCLK max via SMU v11.0.8 mailbox.
    ;    Best-effort on cold bare-metal boot when DPM features are not yet
    ;    enabled (PMFW returns CmdRejectedPrereq -> report 0 MHz).
    mov dword [hal_ctx+HAL_TELEM_GFXCLK_MIN],0
    mov dword [hal_ctx+HAL_TELEM_GFXCLK_MAX],0
    mov dword [hal_ctx+HAL_TELEM_UCLK_MAX],0

    mov edi,PPCLK_GFXCLK
    xor esi,esi
    call nv23_smu_encode_clk_arg
    mov edi,PPSMC_MSG_GET_MIN_DPM_FREQ
    mov esi,eax
    call smu_send_msg
    test eax,eax
    jz .skip_gmin
    mov [hal_ctx+HAL_TELEM_GFXCLK_MIN],edx
.skip_gmin:

    mov edi,PPCLK_GFXCLK
    xor esi,esi
    call nv23_smu_encode_clk_arg
    mov edi,PPSMC_MSG_GET_MAX_DPM_FREQ
    mov esi,eax
    call smu_send_msg
    test eax,eax
    jz .skip_gmax
    mov [hal_ctx+HAL_TELEM_GFXCLK_MAX],edx
.skip_gmax:

    mov edi,PPCLK_UCLK
    xor esi,esi
    call nv23_smu_encode_clk_arg
    mov edi,PPSMC_MSG_GET_MAX_DPM_FREQ
    mov esi,eax
    call smu_send_msg
    test eax,eax
    jz .skip_umax
    mov [hal_ctx+HAL_TELEM_UCLK_MAX],edx
.skip_umax:

    mov eax,[smu_fw_ver]
    mov [hal_ctx+HAL_TELEM_SMU_VER],eax
    mov eax,[vram_mib]
    mov [hal_ctx+HAL_TELEM_VRAM_TOTAL_MB],eax
    mov [hud_vram_total_mb],eax
    mov eax,[hal_ctx+HAL_TELEM_VRAM_USED_MB]
    mov [hud_vram_used_mb],eax
    movzx eax,byte [gfxoff_dis]
    mov [hal_ctx+HAL_TELEM_GFXOFF_DIS],eax
    mov dword [hud_pstate_num],0        ; P0 active compute state

    mov eax,1
    jmp .out
.fail:
    xor eax,eax
.out:
    add rsp,16
    pop rbx
    ret

; ============================================================================
; B8: Publish HAL gpu_ops_table & run 4-stage Dense Qwen3-0.6B forward step
; ============================================================================
; Helper: upload_to_vram(rdi = src_cpu*, esi = bytes) -> rax = vram_va (0 err)
;   Allocates VRAM via GPU_OPS_ALLOC, copies via staging buffer + GPU_OPS_DMA_COPY.
upload_to_vram:
    push rbx
    push r12
    push r13
    push r14
    push r15                            ; 5 pushes -> aligned

    mov r12,rdi                         ; src_cpu
    mov r13d,esi                        ; total bytes

    mov rdi,r13
    mov esi,NV23_ALLOC_VRAM
    gpu_hal_call GPU_OPS_ALLOC
    test rax,rax
    jz .fail
    mov r14,rax                         ; vram_dst_va

    xor r15d,r15d                       ; offset = 0
.lp:
    cmp r15d,r13d
    jae .ok
    mov ebx,r13d
    sub ebx,r15d
    cmp ebx,Q3_UPLOAD_CHUNK
    jbe .ck_ok
    mov ebx,Q3_UPLOAD_CHUNK
.ck_ok:
    mov rdi,[q3_stage_cpu]
    lea rsi,[r12+r15]
    mov ecx,ebx
    rep movsb
    sfence

    lea rdi,[r14+r15]                   ; dst VRAM VA
    mov rsi,[q3_stage_va]               ; src GART VA
    mov rdx,rbx
    gpu_hal_call GPU_OPS_DMA_COPY
    test eax,eax
    jz .fail

    add r15d,ebx
    jmp .lp

.ok:
    mov rax,r14
    jmp .out
.fail:
    xor eax,eax
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; Helper: hal_dispatch_and_wait(rdi = code_va, rsi = karg_va, edx = rsrc1,
;                               ecx = lds_bytes, r8d = grid_x) -> eax (1 ok / 0)
hal_dispatch_and_wait:
    push rbx
    push r12
    sub rsp,8                           ; 16 + 8 = 24 -> aligned
    mov r12d,r8d                        ; grid_x

    mov r10,[q3_karg_cpu]               ; 7th arg: cbuf0_cpu / karg_cpu
    mov r9d,ecx                         ; lds_bytes
    mov r8d,edx                         ; rsrc1
    mov rcx,rsi                         ; karg_va
    mov rsi,rdi                         ; code_va
    xor edx,edx
    mov rdi,[q3_ib_cpu]
    gpu_hal_call GPU_OPS_FILL_LAUNCH
    test eax,eax
    js .fail
    mov ebx,eax                         ; 44 dwords

    mov rdi,[q3_ib_cpu]
    mov esi,r12d
    xor edx,edx
    call nv23_hal_patch_launch

    mov rdi,[q3_ib_va]
    mov esi,ebx
    gpu_hal_call GPU_OPS_SUBMIT
    test rax,rax
    jz .fail

    mov rdi,[dma_cpu]
    add rdi,DMA_OFF_MEC_WB + 0x80
    mov rsi,rax
    gpu_hal_call GPU_OPS_WAIT_U64
    jmp .out
.fail:
    xor eax,eax
.out:
    add rsp,8
    pop r12
    pop rbx
    ret

step_b8_hal_qwen3:
    push rbx
    push r12
    push r13
    push r14
    push r15                            ; 5 pushes -> aligned

    say k_b8_hdr

    ; 1. Initialize NV23_HAL_CTX and publish all 8 slots of gpu_ops_table
    lea rdi,[hal_ctx]
    mov rsi,[fb_mc_base]
    add rsi,VRAM_HAL_POOL_OFF
    mov rdx,[vram_bytes]
    cmp rdx,VRAM_HAL_POOL_OFF + VRAM_TOP_RESERVE
    jbe .fail_init
    sub rdx,VRAM_HAL_POOL_OFF + VRAM_TOP_RESERVE
    mov rcx,GART_VA_HAL_SYS
    mov r8,[dma_cpu]
    add r8,DMA_OFF_HAL_SYS
    mov r9,DMA_HAL_SYS_BYTES
    call nv23_hal_ctx_init
    test eax,eax
    jz .fail_init

    lea rdi,[disc_info]
    mov esi,NV23_SLOT_GC
    xor edx,edx
    xor ecx,ecx
    call nv23_slot_reg_byte_off
    cmp eax,-1
    je .fail_init
    shr eax,2
    mov [hal_ctx+HAL_GC_BASE0],eax

    call nv23_hal_publish

    ; Verify GPU_OPS_PROBE (73FF:1002 RX 6600) and GPU_OPS_INIT via hal_call
    mov eax,(0x73ff << 16) | AMD_VENDOR_ID
    gpu_hal_call GPU_OPS_PROBE
    test rax,rax
    jz .fail_init

    gpu_hal_call GPU_OPS_INIT
    test eax,eax
    jz .fail_init

    ; 2. Query live SMU + THM telemetry via GPU_OPS_TELEMETRY
    xor edi,edi
    gpu_hal_call GPU_OPS_TELEMETRY
    test eax,eax
    jz .fail_telem

    say k_b8_telem1
    mov eax,[hal_ctx+HAL_TELEM_TEMP_C]
    call print_dec
    say k_b8_telem2
    mov eax,[hal_ctx+HAL_TELEM_GFXCLK_MIN]
    call print_dec
    say k_b8_dots
    mov eax,[hal_ctx+HAL_TELEM_GFXCLK_MAX]
    call print_dec
    say k_b8_telem3
    mov eax,[hal_ctx+HAL_TELEM_UCLK_MAX]
    call print_dec
    say k_b8_mhz_nl

    ; 3. Allocate coherent GART sysmem buffers via GPU_OPS_ALLOC(COHERENT)
%macro ALLOC_SYS 3
    mov rdi,%1
    mov esi,NV23_ALLOC_COHERENT
    gpu_hal_call GPU_OPS_ALLOC
    test rax,rax
    jz .fail_alloc
    mov [%2],rax
    lea rdi,[hal_ctx]
    mov rsi,rax
    call nv23_hal_sys_va_to_cpu
    mov [%3],rax
%endmacro

    ALLOC_SYS Q3_UPLOAD_CHUNK, q3_stage_va, q3_stage_cpu   ; 64 KiB DMA stage
    ALLOC_SYS 4096, q3_ib_va, q3_ib_cpu                    ; 4 KiB PM4 IB
    ALLOC_SYS 4096, q3_karg_va, q3_karg_cpu                ; 4 KiB kernargs
    ALLOC_SYS 4096, q3_x_va, q3_x_cpu                      ; 1024 f32 input x
    ALLOC_SYS 4096, q3_wn_va, q3_wn_cpu                    ; 1024 f32 norm weights
    ALLOC_SYS 4096, q3_xnorm_va, q3_xnorm_cpu              ; 1024 f32 RMSNorm out
    ALLOC_SYS 4096, q3_gu_va, q3_gu_cpu                    ; 512 f32 Gate+Up out
    ALLOC_SYS 4096, q3_h_va, q3_h_cpu                      ; 256 f32 SwiGLU out
    ALLOC_SYS 4096, q3_am_va, q3_am_cpu                    ; argmax vout(+0), iout(+64)

    ; 4. Upload all 4 real in-tree RDNA2 Qwen3 kernels into VRAM via SDMA0!
    lea rdi,[amd_rmsnorm_code]
    mov esi,amd_rmsnorm_end - amd_rmsnorm_code
    call upload_to_vram
    test rax,rax
    jz .fail_upload
    mov [q3_code_rms],rax

    lea rdi,[amd_gemv_q8_code]
    mov esi,amd_gemv_q8_end - amd_gemv_q8_code
    call upload_to_vram
    test rax,rax
    jz .fail_upload
    mov [q3_code_gemv],rax

    lea rdi,[amd_swiglu_code]
    mov esi,amd_swiglu_end - amd_swiglu_code
    call upload_to_vram
    test rax,rax
    jz .fail_upload
    mov [q3_code_swiglu],rax

    lea rdi,[amd_argmax_code]
    mov esi,amd_argmax_end - amd_argmax_code
    call upload_to_vram
    test rax,rax
    jz .fail_upload
    mov [q3_code_argmax],rax

    ; 5. Prepare Qwen3 inputs + synthesize & upload 512x1024 Q8_0 weights to VRAM
    call prepare_q3_inputs_and_weights
    test eax,eax
    jz .fail_upload

    ; ------------------------------------------------------------------------
    ; Stage 1: rmsnorm_kernel.inc (H=1024, 1 WG x 256, 32 B LDS)
    ; ------------------------------------------------------------------------
    mov rbx,[q3_karg_cpu]
    mov rax,[q3_x_va]
    mov [rbx+0],rax
    mov rax,[q3_wn_va]
    mov [rbx+8],rax
    mov rax,[q3_xnorm_va]
    mov [rbx+16],rax
    mov dword [rbx+24],Q3_H
    mov dword [rbx+28],0x358637bd       ; eps = 1.0e-6f

    mov rdi,[q3_code_rms]
    mov rsi,[q3_karg_va]
    lea rdx,[amd_rmsnorm_kd]
    mov ecx,[rdx+KD_OFF_LDS]
    mov edx,[rdx+KD_OFF_RSRC1]
    mov r8d,1
    call hal_dispatch_and_wait
    test eax,eax
    jz .fail_submit

    call verify_q3_rmsnorm
    test eax,eax
    jz .fail_rms
    say k_b8_s1_ok

    ; ------------------------------------------------------------------------
    ; Stage 2: gemv_q8_kernel.inc (512 x 1024 Q8_0-SoA Gate+Up, 16 WGs x 256)
    ; ------------------------------------------------------------------------
    mov rbx,[q3_karg_cpu]
    mov rax,[q3_wq_vram]
    mov [rbx+0],rax
    mov rax,[q3_wd_vram]
    mov [rbx+8],rax
    mov rax,[q3_xnorm_va]
    mov [rbx+16],rax
    mov rax,[q3_gu_va]
    mov [rbx+24],rax
    mov dword [rbx+32],Q3_H >> 10       ; 1
    mov dword [rbx+36],Q3_H             ; 1024
    mov dword [rbx+40],0                ; acc = 0
    mov dword [rbx+44],0                ; ksplit = 0

    mov rdi,[q3_code_gemv]
    mov rsi,[q3_karg_va]
    lea rdx,[amd_gemv_q8_kd]
    xor ecx,ecx                         ; ksplit=0 -> 0 LDS
    mov edx,[rdx+KD_OFF_RSRC1]
    mov r8d,(Q3_NGU * 8) / 256          ; 16 workgroups
    call hal_dispatch_and_wait
    test eax,eax
    jz .fail_submit

    call verify_q3_gemv
    test eax,eax
    jz .fail_gemv
    say k_b8_s2_ok

    ; ------------------------------------------------------------------------
    ; Stage 3: swiglu_kernel.inc (N=256, 1 WG x 256, 0 LDS)
    ; ------------------------------------------------------------------------
    mov rbx,[q3_karg_cpu]
    mov rax,[q3_gu_va]
    mov [rbx+0],rax
    mov rax,[q3_h_va]
    mov [rbx+8],rax
    mov dword [rbx+16],Q3_NFF

    mov rdi,[q3_code_swiglu]
    mov rsi,[q3_karg_va]
    lea rdx,[amd_swiglu_kd]
    mov ecx,[rdx+KD_OFF_LDS]
    mov edx,[rdx+KD_OFF_RSRC1]
    mov r8d,1
    call hal_dispatch_and_wait
    test eax,eax
    jz .fail_submit

    call verify_q3_swiglu
    test eax,eax
    jz .fail_swiglu
    say k_b8_s3_ok

    ; ------------------------------------------------------------------------
    ; Stage 4: argmax_kernel.inc (N=256, 1 WG x 256, 64 B LDS -> token_id)
    ; ------------------------------------------------------------------------
    mov rbx,[q3_karg_cpu]
    mov rax,[q3_h_va]
    mov [rbx+0],rax                     ; vin
    mov qword [rbx+8],0                 ; iin = 0 (index = position)
    mov rax,[q3_am_va]
    mov [rbx+16],rax                    ; vout
    add rax,64
    mov [rbx+24],rax                    ; iout
    mov dword [rbx+32],Q3_NFF           ; n = 256
    mov dword [rbx+36],Q3_NFF           ; stride = 256

    mov rdi,[q3_code_argmax]
    mov rsi,[q3_karg_va]
    lea rdx,[amd_argmax_kd]
    mov ecx,[rdx+KD_OFF_LDS]
    mov edx,[rdx+KD_OFF_RSRC1]
    mov r8d,1
    call hal_dispatch_and_wait
    test eax,eax
    jz .fail_submit

    call verify_q3_argmax
    test eax,eax
    jz .fail_argmax

    say k_b8_s4_ok
    mov rbx,[q3_am_cpu]
    mov eax,[rbx+64]
    call print_dec
    say k_b8_s4_tail
    say k_b8_ok
    mov eax,1
    jmp .out

.fail_init:
    say k_fail_b8_init
    jmp .ret0
.fail_telem:
    say k_fail_b8_telem
    jmp .ret0
.fail_alloc:
    say k_fail_b8_alloc
    jmp .ret0
.fail_upload:
    say k_fail_b8_upload
    jmp .ret0
.fail_submit:
    say k_fail_b8_submit
    jmp .ret0
.fail_rms:
    say k_fail_b8_rms
    jmp .ret0
.fail_gemv:
    say k_fail_b8_gemv
    jmp .ret0
.fail_swiglu:
    say k_fail_b8_swi
    jmp .ret0
.fail_argmax:
    say k_fail_b8_am
.ret0:
    xor eax,eax
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; prepare_q3_inputs_and_weights -> eax (1 ok / 0 err)
;   Populates x[1024], w_norm[1024], allocates VRAM for Wq (512 KiB) and
;   Wd (32 KiB), generates deterministic Q8_0-SoA weights in 64 KiB chunks
;   and uploads them to VRAM via GPU_OPS_DMA_COPY.
;   Rows Q3_WIN_TOKEN (gate) and Q3_WIN_TOKEN+256 (up) carry a clean positive
;   bias so token Q3_WIN_TOKEN=173 is the unmistakable SwiGLU+ArgMax winner.
; ----------------------------------------------------------------------------
prepare_q3_inputs_and_weights:
    push rbx
    push r12
    push r13
    push r14
    push r15                            ; 5 pushes -> aligned

    ; 1. Fill x[k] = (+1.0 if even else -1.0) and w_norm[k] = ((k*5+3)&7)-3
    mov r12,[q3_x_cpu]
    mov r13,[q3_wn_cpu]
    xor ecx,ecx
.in_lp:
    cmp ecx,Q3_H
    jae .in_done
    mov eax,0x3f800000                  ; +1.0f
    test ecx,1
    jz .x_st
    mov eax,0xbf800000                  ; -1.0f
.x_st:
    mov [r12+rcx*4],eax
    lea eax,[ecx*4+ecx+3]
    and eax,7
    sub eax,3                           ; [-3..+4]
    cvtsi2ss xmm0,eax
    movss [r13+rcx*4],xmm0
    inc ecx
    jmp .in_lp
.in_done:
    sfence

    ; 2. Allocate VRAM for Wq (512 * 1024 = 512 KiB) and Wd (512 * 32 * 2 = 32 KiB)
    mov rdi,Q3_NGU * Q3_H
    mov esi,NV23_ALLOC_VRAM
    gpu_hal_call GPU_OPS_ALLOC
    test rax,rax
    jz .fail
    mov [q3_wq_vram],rax

    mov rdi,Q3_NGU * Q3_BLOCKS * 2
    mov esi,NV23_ALLOC_VRAM
    gpu_hal_call GPU_OPS_ALLOC
    test rax,rax
    jz .fail
    mov [q3_wd_vram],rax

    ; 3. Generate & upload Wq in 8 chunks of 64 rows (64 KiB each)
    xor r14d,r14d                       ; chunk_row0 = 0..511 step 64
.wq_chunk:
    cmp r14d,Q3_NGU
    jae .wq_done
    mov r12,[q3_stage_cpu]
    xor r15d,r15d                       ; local row 0..63
.wq_row:
    cmp r15d,64
    jae .wq_upload
    lea ebx,[r14d+r15d]                 ; global row r
    mov eax,r15d
    shl eax,10
    lea r8,[r12+rax]                    ; &stage[local_row * 1024]
    xor ecx,ecx                         ; k = 0..1023
.wq_k:
    cmp ecx,Q3_H
    jae .wq_row_next
    ; Base deterministic int8 weight in [-4..+3]
    mov eax,ebx
    imul eax,7
    lea edx,[ecx*2+ecx]
    add eax,edx
    and eax,7
    sub eax,4
    ; Winning gate/up rows (173 and 173+256) align with sign(x[k]*w_norm[k])
    cmp ebx,Q3_WIN_TOKEN
    je .win_bias
    cmp ebx,Q3_WIN_TOKEN + Q3_NFF
    jne .wq_store
.win_bias:
    mov eax,6
    test ecx,1
    jz .wb_chk_wn
    neg eax
.wb_chk_wn:
    lea edx,[ecx*4+ecx+3]
    and edx,7
    sub edx,3
    test edx,edx
    jns .wq_store
    neg eax
.wq_store:
    mov [r8+rcx],al
    inc ecx
    jmp .wq_k
.wq_row_next:
    inc r15d
    jmp .wq_row

.wq_upload:
    sfence
    mov rax,r14
    shl rax,10
    add rax,[q3_wq_vram]
    mov rdi,rax
    mov rsi,[q3_stage_va]
    mov edx,64 * Q3_H
    gpu_hal_call GPU_OPS_DMA_COPY
    test eax,eax
    jz .fail
    add r14d,64
    jmp .wq_chunk
.wq_done:

    ; 4. Generate & upload Wd (512 * 32 * 2 = 32 KiB in 1 DMA transfer)
    mov r12,[q3_stage_cpu]
    lea rbx,[k_q3_f16_scales]
    xor r14d,r14d                       ; row r = 0..511
.wd_row:
    cmp r14d,Q3_NGU
    jae .wd_upload
    xor ecx,ecx                         ; block b = 0..31
.wd_blk:
    cmp ecx,Q3_BLOCKS
    jae .wd_next
    ; Winning rows use constant +0.5f scale (0x3800) so all blocks add constructively
    mov dx,0x3800
    cmp r14d,Q3_WIN_TOKEN
    je .wd_st
    cmp r14d,Q3_WIN_TOKEN + Q3_NFF
    je .wd_st
    lea eax,[r14d+ecx]
    and eax,3
    movzx edx,word [rbx+rax*2]
.wd_st:
    mov eax,r14d
    shl eax,5
    add eax,ecx
    mov [r12+rax*2],dx
    inc ecx
    jmp .wd_blk
.wd_next:
    inc r14d
    jmp .wd_row

.wd_upload:
    sfence
    mov rdi,[q3_wd_vram]
    mov rsi,[q3_stage_va]
    mov edx,Q3_NGU * Q3_BLOCKS * 2
    gpu_hal_call GPU_OPS_DMA_COPY
    test eax,eax
    jz .fail

    mov eax,1
    jmp .out
.fail:
    xor eax,eax
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; Independent CPU reference verifiers for Qwen3 Stages 1-4
; ----------------------------------------------------------------------------
verify_q3_rmsnorm:
    push rbx
    push r12
    push r13
    mov r12,[q3_x_cpu]
    mov r13,[q3_wn_cpu]
    mov rbx,[q3_xnorm_cpu]

    ; mean(x^2) = 1.0 (since x[k] = +/-1.0), inv_rms = 1 / sqrt(1.0 + 1e-6)
    mov eax,0x3f800000
    movd xmm0,eax
    mov eax,0x358637bd
    movd xmm1,eax
    addss xmm0,xmm1
    sqrtss xmm0,xmm0
    mov eax,0x3f800000
    movd xmm2,eax
    divss xmm2,xmm0                     ; xmm2 = inv_rms

    movss xmm4,[k_q3_eps_rms]
    movd xmm5,[k_f32_abs_mask]
    xor ecx,ecx
.lp:
    cmp ecx,Q3_H
    jae .ok
    movss xmm0,[r12+rcx*4]
    mulss xmm0,xmm2
    mulss xmm0,[r13+rcx*4]
    lfence
    movss xmm1,[rbx+rcx*4]
    subss xmm1,xmm0
    andps xmm1,xmm5
    ucomiss xmm1,xmm4
    jp .bad
    ja .bad
    inc ecx
    jmp .lp
.ok:
    mov eax,1
    jmp .out
.bad:
    xor eax,eax
.out:
    pop r13
    pop r12
    pop rbx
    ret

verify_q3_gemv:
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov r12,[q3_xnorm_cpu]
    mov r13,[q3_gu_cpu]
    lea rbx,[k_q3_f32_scales]
    movss xmm4,[k_q3_eps_gemv]
    movd xmm5,[k_f32_abs_mask]

    xor r14d,r14d                       ; row r = 0..511
.row_lp:
    cmp r14d,Q3_NGU
    jae .ok
    xorps xmm0,xmm0                     ; ref_gu[r]
    xor r15d,r15d                       ; block b = 0..31
.blk_lp:
    cmp r15d,Q3_BLOCKS
    jae .cmp_row
    ; Scale for (r, b)
    mov eax,0x3f000000                  ; +0.5f
    movd xmm1,eax
    cmp r14d,Q3_WIN_TOKEN
    je .got_scale
    cmp r14d,Q3_WIN_TOKEN + Q3_NFF
    je .got_scale
    lea eax,[r14d+r15d]
    and eax,3
    movss xmm1,[rbx+rax*4]
.got_scale:
    xorps xmm2,xmm2                     ; block dot
    mov r8d,r15d
    shl r8d,5                           ; k0 = b*32
    xor ecx,ecx
.el_lp:
    cmp ecx,32
    jae .blk_done
    lea r9d,[r8d+ecx]                   ; k
    mov eax,r14d
    imul eax,7
    lea edx,[r9d*2+r9d]
    add eax,edx
    and eax,7
    sub eax,4
    cmp r14d,Q3_WIN_TOKEN
    je .wb
    cmp r14d,Q3_WIN_TOKEN + Q3_NFF
    jne .got_q
.wb:
    mov eax,6
    test r9d,1
    jz .wb_wn
    neg eax
.wb_wn:
    lea edx,[r9d*4+r9d+3]
    and edx,7
    sub edx,3
    test edx,edx
    jns .got_q
    neg eax
.got_q:
    cvtsi2ss xmm3,eax
    mulss xmm3,[r12+r9*4]
    addss xmm2,xmm3
    inc ecx
    jmp .el_lp
.blk_done:
    mulss xmm2,xmm1
    addss xmm0,xmm2
    inc r15d
    jmp .blk_lp

.cmp_row:
    lfence
    movss xmm1,[r13+r14*4]
    subss xmm1,xmm0
    andps xmm1,xmm5
    ucomiss xmm1,xmm4
    jp .bad
    ja .bad
    inc r14d
    jmp .row_lp
.ok:
    mov eax,1
    jmp .out
.bad:
    xor eax,eax
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; f32_swiglu_scalar(xmm0 = g, xmm1 = u) -> xmm0 = g / (1 + exp(-g)) * u
; Uses standard x87 f2xm1/fscale for exact IEEE f32 exp(-g).
f32_swiglu_scalar:
    sub rsp,24                          ; aligned (caller had rsp%16==0 -> +8 +24 = 32)
    fninit                              ; clear any dirty x87 stack left by UEFI GOP ROM
    movss [rsp+0],xmm0                  ; g
    movss [rsp+4],xmm1                  ; u
    ; Compute -g * log2(e), clamped to [-80, +80] to avoid underflow/overflow
    fld dword [rsp+0]                   ; st0 = g
    fchs                                ; st0 = -g
    fldl2e                              ; st0 = log2(e), st1 = -g
    fmulp st1,st0                       ; st0 = x = -g * log2(e)
    ; Clamp x to [-80.0, +80.0]
    fld dword [k_f32_80]
    fcomip st0,st1
    jae .chk_lo
    fstp st0
    fld dword [k_f32_80]
    jmp .do_exp2
.chk_lo:
    fld dword [k_f32_neg80]
    fcomip st0,st1
    jbe .do_exp2
    fstp st0
    fld dword [k_f32_neg80]
.do_exp2:
    ; 2^x = 2^int(x) * (2^frac(x))
    fld st0                             ; st0 = x, st1 = x
    frndint                             ; st0 = n = round(x), st1 = x
    fsub st1,st0                        ; st1 = f = x - n in [-0.5, +0.5], st0 = n
    fxch st1                            ; st0 = f, st1 = n
    f2xm1                               ; st0 = 2^f - 1
    fld1
    faddp st1,st0                       ; st0 = 2^f
    fscale                              ; st0 = 2^f * 2^n = exp(-g)
    fstp st1                            ; pop n
    fld1
    faddp st1,st0                       ; st0 = 1 + exp(-g)
    fld dword [rsp+0]                   ; st0 = g, st1 = 1 + exp(-g)
    fdivrp st1,st0                      ; st0 = g / (1 + exp(-g))
    fmul dword [rsp+4]                  ; st0 = g * sigmoid(g) * u
    fstp dword [rsp+8]
    movss xmm0,[rsp+8]
    add rsp,24
    ret

verify_q3_swiglu:
    push rbx
    push r12
    push r13
    mov r12,[q3_gu_cpu]
    mov r13,[q3_h_cpu]
    xor ebx,ebx
.lp:
    cmp ebx,Q3_NFF
    jae .ok
    movss xmm0,[r12+rbx*4]
    lea eax,[ebx+Q3_NFF]
    movss xmm1,[r12+rax*4]
    call f32_swiglu_scalar
    lfence
    movss xmm1,[r13+rbx*4]
    subss xmm1,xmm0
    movd xmm5,[k_f32_abs_mask]
    andps xmm1,xmm5                     ; |got - ref|
    andps xmm0,xmm5                     ; |ref|
    mulss xmm0,[k_q3_eps_rms]           ; 1e-3 * |ref|
    addss xmm0,[k_q3_eps_gemv]          ; tol = abs_tol + 1e-3 * |ref|
    ucomiss xmm1,xmm0
    jp .bad
    ja .bad
    inc ebx
    jmp .lp
.ok:
    mov eax,1
    jmp .out
.bad:
    xor eax,eax
.out:
    pop r13
    pop r12
    pop rbx
    ret

verify_q3_argmax:
    push rbx
    push r12
    sub rsp,8
    mov r12,[q3_h_cpu]
    movss xmm0,[r12]
    xor ebx,ebx
    mov ecx,1
.lp:
    cmp ecx,Q3_NFF
    jae .chk
    movss xmm1,[r12+rcx*4]
    ucomiss xmm1,xmm0
    jbe .nxt
    movaps xmm0,xmm1
    mov ebx,ecx
.nxt:
    inc ecx
    jmp .lp
.chk:
    cmp ebx,Q3_WIN_TOKEN
    jne .bad
    mov rdx,[q3_am_cpu]
    lfence
    cmp [rdx+64],ebx
    jne .bad
    movss xmm1,[rdx]
    subss xmm1,xmm0
    movd xmm5,[k_f32_abs_mask]
    andps xmm1,xmm5
    ucomiss xmm1,[k_q3_eps_gemv]
    jp .bad
    ja .bad
    mov eax,1
    jmp .out
.bad:
    xor eax,eax
.out:
    add rsp,8
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; B9: Clean teardown (SMU AllowGfxOff, HQD, SDMA0, doorbell, PSP, BM, DMA)
; ----------------------------------------------------------------------------
step_b9_teardown:
    push rbx                            ; 1 push (8 B) -> 16-byte aligned
    mov ebx,1

    cmp byte [gfxoff_dis],0
    je .eng_off
    mov edi,PPSMC_MSG_ALLOW_GFXOFF
    xor esi,esi
    call smu_send_msg
    mov byte [gfxoff_dis],0

.eng_off:
    call nv23_engines_teardown
    NV23_TEARDOWN_COMMON

    say k_b9_done
    mov eax,ebx
    pop rbx
    ret
