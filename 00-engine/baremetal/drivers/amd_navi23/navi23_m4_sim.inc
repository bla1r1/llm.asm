; ============================================================================
; drivers/amd_navi23/navi23_m4_sim.inc - QEMU/OVMF M4 hardware simulator
;
; Included ONLY under -DNV23_SIM (never in hardware images; rejected by
; nv23_m4_audit.py). Extends M3 SDMA0/MEC simulation with:
;   - 2 MiB simulated VRAM allocation pool (fb_mc_base + 64 MiB) in BSS so
;     GPU_OPS_ALLOC(VRAM) + GPU_OPS_DMA_COPY store and execute all 4 real
;     in-tree RDNA2 smoke-test kernels and synthetic Q8_0 weights in VRAM;
;   - MP1 SMU v11.0.8 mailbox (TestMessage, GetSmuVersion, DisallowGfxOff,
;     AllowGfxOff, GetMinDpmFreq, GetMaxDpmFreq);
;   - THM v11.0.8 CG_MULT_THERMAL_STATUS thermal sensor;
;   - Live execution of embedded RDNA2 kernels verified by ISA bytes in VRAM:
;       rmsnorm_kernel.inc, gemv_q8_kernel.inc, swiglu_kernel.inc,
;       argmax_kernel.inc.
;
; Fault injection (-DNV23_M4_FAULT=N):
;   0  full M4 pass (B0-B9) -> NV23 M4 PASS
;   1  SMU mailbox returns PPSMC_Result_Failed -> FAIL step=B7 reason=smu_init
;   2  THM thermal sensor returns invalid 0 C -> FAIL step=B8 reason=telemetry
;   3  SDMA0 DMA copy timeout during kernel upload -> FAIL step=B8 reason=hal_upload
;   4  RMSNorm output corruption -> FAIL step=B8 reason=smoke_rmsnorm
;   5  GEMV Q8_0 output corruption -> FAIL step=B8 reason=smoke_gemv
;   6  SwiGLU output corruption -> FAIL step=B8 reason=smoke_swiglu
;   7  ArgMax index corruption -> FAIL step=B8 reason=smoke_argmax
;   8  MEC compute fence timeout -> FAIL step=B8 reason=hal_submit_timeout
; ============================================================================

%ifndef NV23_M4_FAULT
%define NV23_M4_FAULT 0
%endif

%define SIM_VRAM_MIB        8192
%define SIM_VRAM_BYTES      (SIM_VRAM_MIB << 20)
%define SIM_DISC_OFF        (SIM_VRAM_BYTES - DISCOVERY_TMR_OFFSET)
%define SIM_TMR_REQ_SIZE    0x00600000
%define SIM_VRAM_POOL_SIZE  0x00200000  ; 2 MiB simulated VRAM heap at +64 MiB

; Realistic Navi 23 (RX 6600) SMU / THM telemetry constants
%define SIM_SMU_VERSION     0x003b3100  ; SMU v59.49.0 (Dimgrey Cavefish)
%define SIM_TEMP_C          48
%define SIM_GFXCLK_MIN_MHZ  500
%define SIM_GFXCLK_MAX_MHZ  2490
%define SIM_UCLK_MIN_MHZ    96
%define SIM_UCLK_MAX_MHZ    875

; ----------------------------------------------------------------------------
; sim_setup: Build synthetic IP_DISCOVERY and reset all simulated IP blocks.
; ----------------------------------------------------------------------------
sim_setup:
    push rbx
    push r12
    push r13                            ; 3 pushes -> aligned

    lea rdi,[sim_vram_disc]
    xor eax,eax
    mov ecx,DISCOVERY_TMR_SIZE/8
    rep stosq

    mov dword [sim_gc_inv_ack],0
    mov dword [sim_mm_inv_ack],0
    mov dword [sim_c2p_35],PSP_MBOX_RESP_FLAG
    mov dword [sim_c2p_36],0
    mov dword [sim_c2p_64],0
    mov dword [sim_c2p_67],0
    mov dword [sim_c2p_69],0
    mov dword [sim_c2p_70],0
    mov dword [sim_c2p_71],0
    mov dword [sim_c2p_81],0
    mov dword [sim_bl_mask],0
    mov dword [sim_ring_open],0
    mov dword [sim_cmd_count],0
    mov dword [sim_rlc_boot_stat],0

    ; Doorbell / SDMA0 / MEC / SMU state (seed non-zero reset bits for RMW checks)
    mov dword [sim_db_aper_en],0
    mov dword [sim_sdma_db_range],0
    mov dword [sim_sdma_f32_cntl],SDMA0_F32_CNTL_HALT
    mov dword [sim_sdma_rb_cntl],0
    mov dword [sim_sdma_rb_base],0
    mov dword [sim_sdma_rb_base_hi],0
    mov dword [sim_sdma_rptr_lo],0
    mov dword [sim_sdma_rptr_hi],0
    mov dword [sim_sdma_db_en],0
    mov dword [sim_sdma_db_off],0
    mov dword [sim_sdma_utcl1_cntl],0x500000c1
    mov dword [sim_sdma_utcl1_page],0x00100402
    mov dword [sim_sdma_wptr_poll],0x00100100
    mov qword [sim_sdma_rptr_dw],0

    mov dword [sim_grbm_cntl],0
    mov dword [sim_sh_mem_bases],0
    mov dword [sim_sh_mem_config],0
    mov dword [sim_mec_cntl],CP_MEC_CNTL_ME1_HALT | CP_MEC_CNTL_ME2_HALT
    mov dword [sim_mec_db_lo],0
    mov dword [sim_mec_db_hi],0
    mov dword [sim_hqd_active],0
    mov dword [sim_hqd_pq_base],0
    mov dword [sim_hqd_pq_base_hi],0
    mov dword [sim_hqd_pq_ctrl],0
    mov dword [sim_hqd_db_ctrl],0
    mov dword [sim_hqd_rptr_lo],0
    mov dword [sim_hqd_rptr_hi],0
    mov dword [sim_hqd_vmid],0
    mov dword [sim_pq_status],0
    mov qword [sim_mec_rptr_dw],0
    mov dword [sim_disp_count],0

    mov dword [sim_mp1_arg],0
    mov dword [sim_mp1_resp],PPSMC_RESULT_OK
    mov dword [sim_gfxoff_dis],0

    ; Populate synthetic Dimgrey Cavefish IP_DISCOVERY with valid checksums
    lea rdi,[sim_vram_disc]
    lea rsi,[sim_ipd_template]
    mov ecx,SIM_IPD_TEMPLATE_SIZE
    rep movsb
    lea r12,[sim_vram_disc]
    movzx eax,word [r12+BHDR_TABLE_LIST_V1+TINFO_OFFSET]
    lea rdi,[r12+rax]
    movzx esi,word [rdi+IHDR_SIZE]
    call nv23_checksum16
    mov [r12+BHDR_TABLE_LIST_V1+TINFO_CHECKSUM],ax
    lea rdi,[r12+BHDR_CSUM_START]
    movzx esi,word [r12+BHDR_BINARY_SIZE]
    sub esi,BHDR_CSUM_START
    call nv23_checksum16
    mov [r12+BHDR_CHECKSUM],ax

    pop r13
    pop r12
    pop rbx
    ret

sim_patch_cfg:
    mov word [cfg_cmd],0x0003
    ret

sim_setup_bars:
    mov rax,0x0000002c00000000
    mov [bar_base+0*8],rax
    mov rax,SIM_VRAM_BYTES
    mov [bar_len+0*8],rax
    mov qword [bar_flags+0*8],2
    mov rax,0x0000002e00000000
    mov [bar_base+2*8],rax
    mov qword [bar_len+2*8],0x10000000
    mov qword [bar_flags+2*8],2
    mov eax,0xde100000
    mov [bar_base+5*8],rax
    mov qword [bar_len+5*8],0x00100000
    mov qword [bar_flags+5*8],0
    ret

; ----------------------------------------------------------------------------
; sim_load_firmwares: Synthesize valid SOS/TA/RLC/MEC/SDMA containers in BSS.
; ----------------------------------------------------------------------------
sim_load_firmwares:
    lea rdi,[fw_sos_buf]
    xor eax,eax
    mov ecx,2048/8
    rep stosq
    lea rdi,[fw_sos_buf]
    mov dword [rdi+UCODE_SIZE_BYTES],2048
    mov dword [rdi+UCODE_HDR_SIZE_BYTES],PSP_HDR_V1_3_SIZE
    mov word  [rdi+UCODE_HDR_VER_MAJ],1
    mov word  [rdi+UCODE_HDR_VER_MIN],3
    mov dword [rdi+UCODE_VERSION],0x00230b09
    mov dword [rdi+UCODE_DATA_SIZE],1792
    mov dword [rdi+UCODE_ARRAY_OFFSET],256
    mov dword [rdi+PSP_V13_SOS_DESC+PSP_DESC_OFF],512
    mov dword [rdi+PSP_V13_SOS_DESC+PSP_DESC_SIZE],512
    mov dword [rdi+PSP_V13_TOC_DESC+PSP_DESC_VER],3
    mov dword [rdi+PSP_V13_TOC_DESC+PSP_DESC_OFF],1024
    mov dword [rdi+PSP_V13_TOC_DESC+PSP_DESC_SIZE],256
    mov dword [rdi+PSP_V13_KDB_DESC+PSP_DESC_VER],0x01002300
    mov dword [rdi+PSP_V13_KDB_DESC+PSP_DESC_OFF],1280
    mov dword [rdi+PSP_V13_KDB_DESC+PSP_DESC_SIZE],256
    mov dword [rdi+PSP_V13_SPL_DESC+PSP_DESC_VER],0x01002300
    mov dword [rdi+PSP_V13_SPL_DESC+PSP_DESC_OFF],1536
    mov dword [rdi+PSP_V13_SPL_DESC+PSP_DESC_SIZE],256
    mov dword [fw_sos_len],2048

    lea rdi,[fw_ta_buf]
    xor eax,eax
    mov ecx,768/8
    rep stosq
    lea rdi,[fw_ta_buf]
    mov dword [rdi+UCODE_SIZE_BYTES],768
    mov dword [rdi+UCODE_HDR_SIZE_BYTES],52
    mov word  [rdi+UCODE_HDR_VER_MAJ],2
    mov word  [rdi+UCODE_HDR_VER_MIN],0
    mov dword [rdi+UCODE_ARRAY_OFFSET],256
    mov dword [rdi+TA_V20_COUNT],1
    mov dword [rdi+TA_V20_BINS+TA_BIN_FW_TYPE],TA_FW_TYPE_PSP_ASD
    mov dword [rdi+TA_V20_BINS+TA_BIN_FW_VER],0x21000119
    mov dword [rdi+TA_V20_BINS+TA_BIN_OFFSET],0
    mov dword [rdi+TA_V20_BINS+TA_BIN_SIZE],512
    mov dword [fw_ta_len],768

    lea rdi,[fw_rlc_buf]
    xor eax,eax
    mov ecx,1536/8
    rep stosq
    lea rdi,[fw_rlc_buf]
    mov dword [rdi+UCODE_SIZE_BYTES],1536
    mov dword [rdi+UCODE_HDR_SIZE_BYTES],RLC_V24_HDR_SIZE
    mov word  [rdi+UCODE_HDR_VER_MAJ],2
    mov word  [rdi+UCODE_HDR_VER_MIN],4
    mov dword [rdi+UCODE_VERSION],0x00000056
    mov dword [rdi+UCODE_DATA_SIZE],256
    mov dword [rdi+UCODE_ARRAY_OFFSET],256
    mov dword [rdi+RLC_V21_CNTL_SIZE],128
    mov dword [rdi+RLC_V21_CNTL_OFF],512
    mov dword [rdi+RLC_V21_GPM_SIZE],128
    mov dword [rdi+RLC_V21_GPM_OFF],640
    mov dword [rdi+RLC_V21_SRM_SIZE],128
    mov dword [rdi+RLC_V21_SRM_OFF],768
    mov dword [rdi+RLC_V22_IRAM_SIZE],128
    mov dword [rdi+RLC_V22_IRAM_OFF],896
    mov dword [rdi+RLC_V22_DRAM_SIZE],128
    mov dword [rdi+RLC_V22_DRAM_OFF],1024
    mov dword [rdi+RLC_V24_GTAP_SIZE],128
    mov dword [rdi+RLC_V24_GTAP_OFF],1152
    mov dword [rdi+RLC_V24_SE0_SIZE],128
    mov dword [rdi+RLC_V24_SE0_OFF],1280
    mov dword [rdi+RLC_V24_SE1_SIZE],128
    mov dword [rdi+RLC_V24_SE1_OFF],1408
    mov dword [fw_rlc_len],1536

    lea rdi,[fw_mec_buf]
    xor eax,eax
    mov ecx,1280/8
    rep stosq
    lea rdi,[fw_mec_buf]
    mov dword [rdi+UCODE_SIZE_BYTES],1280
    mov dword [rdi+UCODE_HDR_SIZE_BYTES],GFX_V10_HDR_SIZE
    mov word  [rdi+UCODE_HDR_VER_MAJ],1
    mov word  [rdi+UCODE_HDR_VER_MIN],0
    mov dword [rdi+UCODE_VERSION],0x00000086
    mov dword [rdi+UCODE_DATA_SIZE],1024
    mov dword [rdi+UCODE_ARRAY_OFFSET],256
    mov dword [rdi+GFX_V10_JT_OFFSET],224
    mov dword [rdi+GFX_V10_JT_SIZE],32
    mov dword [fw_mec_len],1280

    lea rdi,[fw_sdma_buf]
    xor eax,eax
    mov ecx,1280/8
    rep stosq
    lea rdi,[fw_sdma_buf]
    mov dword [rdi+UCODE_SIZE_BYTES],1280
    mov dword [rdi+UCODE_HDR_SIZE_BYTES],SDMA_V10_HDR_SIZE
    mov word  [rdi+UCODE_HDR_VER_MAJ],1
    mov word  [rdi+UCODE_HDR_VER_MIN],0
    mov dword [rdi+UCODE_VERSION],0x0000003c
    mov dword [rdi+UCODE_DATA_SIZE],1024
    mov dword [rdi+UCODE_ARRAY_OFFSET],256
    mov dword [rdi+SDMA_V10_JT_OFFSET],224
    mov dword [rdi+SDMA_V10_JT_SIZE],32
    mov dword [fw_sdma_len],1280

    ; 6. SMC v2.0
    lea rdi,[fw_smc_buf]
    xor eax,eax
    mov ecx,512/8
    rep stosq
    lea rdi,[fw_smc_buf]
    mov dword [rdi+UCODE_SIZE_BYTES],512
    mov dword [rdi+UCODE_HDR_SIZE_BYTES],SMC_V20_HDR_SIZE
    mov word  [rdi+UCODE_HDR_VER_MAJ],2
    mov word  [rdi+UCODE_HDR_VER_MIN],0
    mov dword [rdi+UCODE_VERSION],0x003b3200
    mov dword [rdi+UCODE_DATA_SIZE],256
    mov dword [rdi+UCODE_ARRAY_OFFSET],256
    mov dword [fw_smc_len],512

    mov eax,1
    ret

; ----------------------------------------------------------------------------
; sim_va_to_cpu(rdi = gpu_va) -> rax (CPU ptr, or 0 if unmapped)
;   Resolves:
;     1) Simulated 2 MiB VRAM heap at fb_mc_base + VRAM_HAL_POOL_OFF
;     2) Real Context0 GART PTE table at [dma_cpu + DMA_OFF_GART]
; ----------------------------------------------------------------------------
sim_va_to_cpu:
    mov rdx,[fb_mc_base]
    add rdx,VRAM_HAL_POOL_OFF
    mov rax,rdi
    sub rax,rdx
    cmp rax,SIM_VRAM_POOL_SIZE
    jae .check_gart
    lea rcx,[sim_vram_pool]
    add rax,rcx
    ret

.check_gart:
    cmp rdi,GART_VA_END + 1
    jae .unmapped
    mov rcx,rdi
    shr rcx,12
    mov rdx,[dma_cpu]
    add rdx,DMA_OFF_GART
    mov rax,[rdx+rcx*8]
    test rax,AMDGPU_PTE_VALID
    jz .unmapped
    mov r8,AMDGPU_ADDR_MASK
    and rax,r8
    sub rax,[dma_dev]
    cmp rax,DMA_ARENA_BYTES
    jae .unmapped
    add rax,[dma_cpu]
    mov r8,rdi
    and r8,0xfff
    add rax,r8
    ret
.unmapped:
    xor eax,eax
    ret

; ----------------------------------------------------------------------------
; sim_bar5_rd32(edi = byte_off) -> eax (u32), edx (0 ok)
; ----------------------------------------------------------------------------
sim_bar5_rd32:
    cmp edi,mmRCC_CONFIG_MEMSIZE * 4
    jne .chk_fb_base
    mov eax,SIM_VRAM_MIB
    xor edx,edx
    ret
.chk_fb_base:
    cmp edi,(0x1260 + regGCMC_VM_FB_LOCATION_BASE) * 4
    je .ret_fb_base
    cmp edi,(0x1a000 + regMMMC_VM_FB_LOCATION_BASE) * 4
    je .ret_fb_base
    jmp .chk_fb_top
.ret_fb_base:
    mov eax,0x00008000
    xor edx,edx
    ret
.chk_fb_top:
    cmp edi,(0x1260 + regGCMC_VM_FB_LOCATION_TOP) * 4
    jne .chk_rlc_boot
    mov eax,0x000081ff
    xor edx,edx
    ret
.chk_rlc_boot:
    cmp edi,(0x0a000 + regRLC_RLCS_BOOTLOAD_STATUS) * 4
    jne .chk_gc_ack
    mov eax,[sim_rlc_boot_stat]
    xor edx,edx
    ret
.chk_gc_ack:
    cmp edi,(0x1260 + regGCVM_INVALIDATE_ENG0_ACK) * 4
    jne .chk_mm_ack
    mov eax,[sim_gc_inv_ack]
    xor edx,edx
    ret
.chk_mm_ack:
    cmp edi,(0x1a000 + regMMVM_INVALIDATE_ENG0_ACK) * 4
    jne .chk_c2p35
    mov eax,[sim_mm_inv_ack]
    xor edx,edx
    ret
.chk_c2p35:
    cmp edi,(0x16000 + regMP0_SMN_C2PMSG_35) * 4
    jne .chk_c2p64
    mov eax,[sim_c2p_35]
    xor edx,edx
    ret
.chk_c2p64:
    cmp edi,(0x16000 + regMP0_SMN_C2PMSG_64) * 4
    jne .chk_c2p67
    mov eax,[sim_c2p_64]
    xor edx,edx
    ret
.chk_c2p67:
    cmp edi,(0x16000 + regMP0_SMN_C2PMSG_67) * 4
    jne .chk_c2p81
    mov eax,[sim_c2p_67]
    xor edx,edx
    ret
.chk_c2p81:
    cmp edi,(0x16000 + regMP0_SMN_C2PMSG_81) * 4
    jne .chk_hqd_act
    mov eax,[sim_c2p_81]
    xor edx,edx
    ret
.chk_hqd_act:
    cmp edi,(0x1260 + GC_CP_HQD_ACTIVE_OFF) * 4
    jne .chk_sdma_f32_r
    mov eax,[sim_hqd_active]
    xor edx,edx
    ret
.chk_sdma_f32_r:
    cmp edi,(0x1260 + GC_SDMA0_F32_CNTL_OFF) * 4
    jne .chk_sdma_rb_r
    mov eax,[sim_sdma_f32_cntl]
    xor edx,edx
    ret
.chk_sdma_rb_r:
    cmp edi,(0x1260 + GC_SDMA0_GFX_RB_CNTL_OFF) * 4
    jne .chk_sdma_utcl1_r
    mov eax,[sim_sdma_rb_cntl]
    xor edx,edx
    ret
.chk_sdma_utcl1_r:
    cmp edi,(0x1260 + GC_SDMA0_UTCL1_CNTL_OFF) * 4
    jne .chk_sdma_page_r
    mov eax,[sim_sdma_utcl1_cntl]
    xor edx,edx
    ret
.chk_sdma_page_r:
    cmp edi,(0x1260 + GC_SDMA0_UTCL1_PAGE_OFF) * 4
    jne .chk_sdma_wpoll_r
    mov eax,[sim_sdma_utcl1_page]
    xor edx,edx
    ret
.chk_sdma_wpoll_r:
    cmp edi,(0x1260 + GC_SDMA0_GFX_WPTR_POLL_CNTL_OFF) * 4
    jne .chk_mp1_arg
    mov eax,[sim_sdma_wptr_poll]
    xor edx,edx
    ret
.chk_mp1_arg:
    cmp edi,(0x16000 + MP1_C2PMSG_82_OFF) * 4
    jne .chk_mp1_resp
    mov eax,[sim_mp1_arg]
    xor edx,edx
    ret
.chk_mp1_resp:
    cmp edi,(0x16000 + MP1_C2PMSG_90_OFF) * 4
    jne .chk_thm_temp
    mov eax,[sim_mp1_resp]
    xor edx,edx
    ret
.chk_thm_temp:
    cmp edi,(0x16600 + THM_CG_MULT_THERMAL_STATUS_OFF) * 4
    jne .zero
%if NV23_M4_FAULT == 2
    xor eax,eax                         ; inject invalid 0 C thermal reading
%else
    mov eax,(SIM_TEMP_C << THM_CTF_TEMP_SHIFT)
%endif
    xor edx,edx
    ret
.zero:
    xor eax,eax
    xor edx,edx
    ret

; ----------------------------------------------------------------------------
; sim_bar5_wr32(edi = byte_off, esi = val) -> eax (1 ok)
; ----------------------------------------------------------------------------
sim_bar5_wr32:
    cmp edi,(0x1260 + regGCVM_INVALIDATE_ENG0_REQ) * 4
    jne .chk_mm_req
    mov eax,esi
    and eax,0xffff
    mov [sim_gc_inv_ack],eax
    mov eax,1
    ret
.chk_mm_req:
    cmp edi,(0x1a000 + regMMVM_INVALIDATE_ENG0_REQ) * 4
    jne .chk_w36
    mov eax,esi
    and eax,0xffff
    mov [sim_mm_inv_ack],eax
    mov eax,1
    ret
.chk_w36:
    cmp edi,(0x16000 + regMP0_SMN_C2PMSG_36) * 4
    jne .chk_w35
    mov [sim_c2p_36],esi
    mov eax,1
    ret
.chk_w35:
    cmp edi,(0x16000 + regMP0_SMN_C2PMSG_35) * 4
    jne .chk_w69
    cmp esi,PSP_BL_LOAD_SOSDRV
    jne .bl_ok
    mov dword [sim_c2p_81],1
    mov dword [sim_c2p_64],PSP_MBOX_RESP_FLAG
.bl_ok:
    mov dword [sim_c2p_35],PSP_MBOX_RESP_FLAG
    mov eax,1
    ret
.chk_w69:
    cmp edi,(0x16000 + regMP0_SMN_C2PMSG_69) * 4
    jne .chk_w70
    mov [sim_c2p_69],esi
    mov eax,1
    ret
.chk_w70:
    cmp edi,(0x16000 + regMP0_SMN_C2PMSG_70) * 4
    jne .chk_w71
    mov [sim_c2p_70],esi
    mov eax,1
    ret
.chk_w71:
    cmp edi,(0x16000 + regMP0_SMN_C2PMSG_71) * 4
    jne .chk_w64
    mov [sim_c2p_71],esi
    mov eax,1
    ret
.chk_w64:
    cmp edi,(0x16000 + regMP0_SMN_C2PMSG_64) * 4
    jne .chk_w67
    cmp esi,PSP_CTRL_INIT_KM_RING
    jne .r_dest
    mov dword [sim_ring_open],1
    mov dword [sim_c2p_67],0
    mov dword [sim_c2p_64],PSP_MBOX_RESP_FLAG
    mov eax,1
    ret
.r_dest:
    mov dword [sim_ring_open],0
    mov dword [sim_c2p_64],PSP_MBOX_RESP_FLAG
    mov eax,1
    ret
.chk_w67:
    cmp edi,(0x16000 + regMP0_SMN_C2PMSG_67) * 4
    jne .chk_mp1_arg
    push rbx
    push r12
    mov r12d,[sim_c2p_67]
    mov [sim_c2p_67],esi
    cmp dword [sim_ring_open],0
    je .w67_done
    mov rbx,[dma_cpu]
    mov eax,r12d
    shl eax,2
    lea r8,[rbx+DMA_OFF_PSP_RING+rax]
    lea r9,[rbx+DMA_OFF_PSP_CMD]
    mov edx,[r8+PSP_RBF_FENCE_VAL]
    mov eax,[r9+PSP_CMD_ID_OFF]
    cmp eax,PSP_CMD_LOAD_TOC
    jne .w67_chk_auto
    mov dword [r9+PSP_RESP_TMR_SIZE_OFF],SIM_TMR_REQ_SIZE
    jmp .w67_ok
.w67_chk_auto:
    cmp eax,PSP_CMD_AUTOLOAD_RLC
    jne .w67_ok
    mov dword [sim_rlc_boot_stat],RLC_BOOTLOAD_COMPLETE_MASK
.w67_ok:
    mov dword [r9+PSP_RESP_STATUS_OFF],0
    mov [rbx+DMA_OFF_PSP_FENCE],edx
.w67_done:
    pop r12
    pop rbx
    mov eax,1
    ret

    ; --- MP1 SMU v11.0.8 mailbox ---
.chk_mp1_arg:
    cmp edi,(0x16000 + MP1_C2PMSG_82_OFF) * 4
    jne .chk_mp1_resp
    mov [sim_mp1_arg],esi
    mov eax,1
    ret
.chk_mp1_resp:
    cmp edi,(0x16000 + MP1_C2PMSG_90_OFF) * 4
    jne .chk_mp1_msg
    mov [sim_mp1_resp],esi
    mov eax,1
    ret
.chk_mp1_msg:
    cmp edi,(0x16000 + MP1_C2PMSG_66_OFF) * 4
    jne .chk_nbio_aper
%if NV23_M4_FAULT == 1
    mov dword [sim_mp1_resp],PPSMC_RESULT_FAILED
    mov eax,1
    ret
%endif
    cmp esi,PPSMC_MSG_TEST_MESSAGE
    jne .smu_ver
    inc dword [sim_mp1_arg]
    mov dword [sim_mp1_resp],PPSMC_RESULT_OK
    mov eax,1
    ret
.smu_ver:
    cmp esi,PPSMC_MSG_GET_SMU_VERSION
    jne .smu_dis_goff
    mov dword [sim_mp1_arg],SIM_SMU_VERSION
    mov dword [sim_mp1_resp],PPSMC_RESULT_OK
    mov eax,1
    ret
.smu_dis_goff:
    cmp esi,PPSMC_MSG_DISALLOW_GFXOFF
    jne .smu_alw_goff
    mov dword [sim_gfxoff_dis],1
    mov dword [sim_mp1_resp],PPSMC_RESULT_OK
    mov eax,1
    ret
.smu_alw_goff:
    cmp esi,PPSMC_MSG_ALLOW_GFXOFF
    jne .smu_min_clk
    mov dword [sim_gfxoff_dis],0
    mov dword [sim_mp1_resp],PPSMC_RESULT_OK
    mov eax,1
    ret
.smu_min_clk:
    cmp esi,PPSMC_MSG_GET_MIN_DPM_FREQ
    jne .smu_max_clk
    mov eax,[sim_mp1_arg]
    shr eax,16
    cmp eax,PPCLK_GFXCLK
    jne .smu_min_uclk
    mov dword [sim_mp1_arg],SIM_GFXCLK_MIN_MHZ
    jmp .smu_ok
.smu_min_uclk:
    mov dword [sim_mp1_arg],SIM_UCLK_MIN_MHZ
    jmp .smu_ok
.smu_max_clk:
    cmp esi,PPSMC_MSG_GET_MAX_DPM_FREQ
    jne .smu_ok
    mov eax,[sim_mp1_arg]
    shr eax,16
    cmp eax,PPCLK_GFXCLK
    jne .smu_max_uclk
    mov dword [sim_mp1_arg],SIM_GFXCLK_MAX_MHZ
    jmp .smu_ok
.smu_max_uclk:
    mov dword [sim_mp1_arg],SIM_UCLK_MAX_MHZ
.smu_ok:
    mov dword [sim_mp1_resp],PPSMC_RESULT_OK
    mov eax,1
    ret

    ; --- NBIO doorbell aperture / SDMA0 / MEC ---
.chk_nbio_aper:
    cmp edi,(0x0d20 + NBIO_RCC_DOORBELL_APER_EN_OFF) * 4
    jne .chk_nbio_sdma
    mov [sim_db_aper_en],esi
    mov eax,1
    ret
.chk_nbio_sdma:
    cmp edi,(0x0d20 + NBIO_BIF_SDMA0_DB_RANGE_OFF) * 4
    jne .chk_sdma_f32
    mov [sim_sdma_db_range],esi
    mov eax,1
    ret
.chk_sdma_f32:
    cmp edi,(0x1260 + GC_SDMA0_F32_CNTL_OFF) * 4
    jne .chk_sdma_rb
    mov [sim_sdma_f32_cntl],esi
    mov eax,1
    ret
.chk_sdma_rb:
    cmp edi,(0x1260 + GC_SDMA0_GFX_RB_CNTL_OFF) * 4
    jne .chk_sdma_base
    mov [sim_sdma_rb_cntl],esi
    mov eax,1
    ret
.chk_sdma_base:
    cmp edi,(0x1260 + GC_SDMA0_GFX_RB_BASE_OFF) * 4
    jne .chk_sdma_base_hi
    mov [sim_sdma_rb_base],esi
    mov eax,1
    ret
.chk_sdma_base_hi:
    cmp edi,(0x1260 + GC_SDMA0_GFX_RB_BASE_HI_OFF) * 4
    jne .chk_sdma_rptr_lo
    mov [sim_sdma_rb_base_hi],esi
    mov eax,1
    ret
.chk_sdma_rptr_lo:
    cmp edi,(0x1260 + GC_SDMA0_GFX_RPTR_ADDR_LO_OFF) * 4
    jne .chk_sdma_rptr_hi
    mov [sim_sdma_rptr_lo],esi
    mov eax,1
    ret
.chk_sdma_rptr_hi:
    cmp edi,(0x1260 + GC_SDMA0_GFX_RPTR_ADDR_HI_OFF) * 4
    jne .chk_sdma_db_en
    mov [sim_sdma_rptr_hi],esi
    mov eax,1
    ret
.chk_sdma_db_en:
    cmp edi,(0x1260 + GC_SDMA0_GFX_DOORBELL_OFF) * 4
    jne .chk_sdma_db_off
    mov [sim_sdma_db_en],esi
    mov eax,1
    ret
.chk_sdma_db_off:
    cmp edi,(0x1260 + GC_SDMA0_GFX_DB_OFFSET_OFF) * 4
    jne .chk_sdma_utcl1_w
    mov [sim_sdma_db_off],esi
    mov eax,1
    ret
.chk_sdma_utcl1_w:
    cmp edi,(0x1260 + GC_SDMA0_UTCL1_CNTL_OFF) * 4
    jne .chk_sdma_page_w
    mov [sim_sdma_utcl1_cntl],esi
    mov eax,1
    ret
.chk_sdma_page_w:
    cmp edi,(0x1260 + GC_SDMA0_UTCL1_PAGE_OFF) * 4
    jne .chk_sdma_wpoll_w
    mov [sim_sdma_utcl1_page],esi
    mov eax,1
    ret
.chk_sdma_wpoll_w:
    cmp edi,(0x1260 + GC_SDMA0_GFX_WPTR_POLL_CNTL_OFF) * 4
    jne .chk_grbm
    mov [sim_sdma_wptr_poll],esi
    mov eax,1
    ret
.chk_grbm:
    cmp edi,(0x1260 + GC_GRBM_GFX_CNTL_OFF) * 4
    jne .chk_sh_bases
    mov [sim_grbm_cntl],esi
    mov eax,1
    ret
.chk_sh_bases:
    cmp edi,(0x1260 + GC_SH_MEM_BASES_OFF) * 4
    jne .chk_sh_cfg
    mov [sim_sh_mem_bases],esi
    mov eax,1
    ret
.chk_sh_cfg:
    cmp edi,(0x1260 + GC_SH_MEM_CONFIG_OFF) * 4
    jne .chk_mec_cntl
    mov [sim_sh_mem_config],esi
    mov eax,1
    ret
.chk_mec_cntl:
    cmp edi,(0x1260 + GC_CP_MEC_CNTL_OFF) * 4
    jne .chk_mec_db_lo
    mov [sim_mec_cntl],esi
    mov eax,1
    ret
.chk_mec_db_lo:
    cmp edi,(0x1260 + GC_CP_MEC_DB_RANGE_LO_OFF) * 4
    jne .chk_mec_db_hi
    mov [sim_mec_db_lo],esi
    mov eax,1
    ret
.chk_mec_db_hi:
    cmp edi,(0x1260 + GC_CP_MEC_DB_RANGE_HI_OFF) * 4
    jne .chk_hqd_act
    mov [sim_mec_db_hi],esi
    mov eax,1
    ret
.chk_hqd_act:
    cmp edi,(0x1260 + GC_CP_HQD_ACTIVE_OFF) * 4
    jne .chk_hqd_deq
    and esi,1
    mov [sim_hqd_active],esi
    mov eax,1
    ret
.chk_hqd_deq:
    cmp edi,(0x1260 + GC_CP_HQD_DEQUEUE_REQ_OFF) * 4
    jne .chk_hqd_pq_lo
    test esi,1
    jz .ok_wr
    mov dword [sim_hqd_active],0
    mov eax,1
    ret
.chk_hqd_pq_lo:
    cmp edi,(0x1260 + GC_CP_HQD_PQ_BASE_OFF) * 4
    jne .chk_hqd_pq_hi
    mov [sim_hqd_pq_base],esi
    mov eax,1
    ret
.chk_hqd_pq_hi:
    cmp edi,(0x1260 + GC_CP_HQD_PQ_BASE_HI_OFF) * 4
    jne .chk_hqd_pq_ctrl
    mov [sim_hqd_pq_base_hi],esi
    mov eax,1
    ret
.chk_hqd_pq_ctrl:
    cmp edi,(0x1260 + GC_CP_HQD_PQ_CONTROL_OFF) * 4
    jne .chk_hqd_db
    mov [sim_hqd_pq_ctrl],esi
    mov eax,1
    ret
.chk_hqd_db:
    cmp edi,(0x1260 + GC_CP_HQD_PQ_DB_CTRL_OFF) * 4
    jne .chk_hqd_rptr_lo
    mov [sim_hqd_db_ctrl],esi
    mov eax,1
    ret
.chk_hqd_rptr_lo:
    cmp edi,(0x1260 + GC_CP_HQD_PQ_RPTR_ADDR_OFF) * 4
    jne .chk_hqd_rptr_hi
    mov [sim_hqd_rptr_lo],esi
    mov eax,1
    ret
.chk_hqd_rptr_hi:
    cmp edi,(0x1260 + GC_CP_HQD_PQ_RPTR_ADDR_HI_OFF) * 4
    jne .chk_hqd_vmid
    mov [sim_hqd_rptr_hi],esi
    mov eax,1
    ret
.chk_hqd_vmid:
    cmp edi,(0x1260 + GC_CP_HQD_VMID_OFF) * 4
    jne .chk_pq_st
    mov [sim_hqd_vmid],esi
    mov eax,1
    ret
.chk_pq_st:
    cmp edi,(0x1260 + GC_CP_PQ_STATUS_OFF) * 4
    jne .ok_wr
    mov [sim_pq_status],esi
.ok_wr:
    mov eax,1
    ret

; ----------------------------------------------------------------------------
; sim_bar0_rd32_buf(rdi = vram_off, esi = count_dw, rdx = dst) -> eax (1 ok)
; ----------------------------------------------------------------------------
sim_bar0_rd32_buf:
    push rsi
    push rdi
    mov r8,rdi
    sub r8,VRAM_GART_REL_OFF
    jb .chk_disc
    mov eax,esi
    shl rax,2
    lea r9,[r8+rax]
    cmp r9,4096
    ja .chk_disc
    mov rdi,rdx
    mov ecx,esi
    xor eax,eax
    rep stosd
    mov eax,1
    pop rdi
    pop rsi
    ret
.chk_disc:
    mov r8,SIM_DISC_OFF
    sub rdi,r8
    jb .oob
    mov eax,esi
    shl rax,2
    lea r9,[rdi+rax]
    cmp r9,DISCOVERY_TMR_SIZE
    ja .oob
    lea r8,[sim_vram_disc]
    add r8,rdi
    mov rdi,rdx
    mov rsi,r8
    mov ecx,eax
    shr ecx,2
    rep movsd
    mov eax,1
    pop rdi
    pop rsi
    ret
.oob:
    xor eax,eax
    pop rdi
    pop rsi
    ret

sim_bar0_wr32_buf:
    mov r8,rdi
    sub r8,VRAM_GART_REL_OFF
    jb .bad
    mov eax,esi
    shl rax,2
    lea r9,[r8+rax]
    cmp r9,4096
    ja .bad
    mov eax,1
    ret
.bad:
    xor eax,eax
    ret

; ----------------------------------------------------------------------------
; sim_bar2_wr64(edi = bar2_byte_off, rsi = val64) -> eax (1 ok)
; ----------------------------------------------------------------------------
sim_bar2_wr64:
    push rbx
    push r12
    push r13
    push r14
    push r15

    test dword [sim_db_aper_en],NBIO_DOORBELL_APER_EN_BIT
    jz .done

    cmp edi,NV23_DB_SDMA0_IDX * 4
    je .do_sdma0
    cmp edi,NV23_DB_MEC_RING0_IDX * 4
    je .do_mec0
    jmp .done

.do_sdma0:
    mov rdi,rsi
    call sim_exec_sdma0
    jmp .done

.do_mec0:
    mov rdi,rsi
    call sim_exec_mec0

.done:
    mov eax,1
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; sim_exec_sdma0(rdi = wptr_bytes)
; ----------------------------------------------------------------------------
sim_exec_sdma0:
    push rbx
    push r12
    push r13
    push r14
    push r15

%if NV23_M4_FAULT == 3
    jmp .done                           ; inject SDMA0 DMA timeout
%endif

    test dword [sim_sdma_f32_cntl],SDMA0_F32_CNTL_HALT
    jnz .done
    test dword [sim_sdma_rb_cntl],SDMA0_RB_ENABLE
    jz .done
    test dword [sim_sdma_db_en],SDMA0_DOORBELL_ENABLE
    jz .done
    cmp dword [sim_sdma_utcl1_cntl],(0x500000c1 | SDMA0_UTCL1_CNTL_SET)
    jne .done
    cmp dword [sim_sdma_utcl1_page],(0x00100402 | SDMA0_UTCL1_PAGE_LLC_NOALLOC)
    jne .done
    cmp dword [sim_sdma_wptr_poll],(0x00100100 | SDMA0_WPTR_POLL_F32_EN)
    jne .done

    mov r15,rdi
    shr r15,2
    mov eax,[sim_sdma_rb_base_hi]
    shl rax,32
    mov edx,[sim_sdma_rb_base]
    or rax,rdx
    shl rax,8
    mov rdi,rax
    call sim_va_to_cpu
    test rax,rax
    jz .done
    mov rbx,rax

    mov r12,[sim_sdma_rptr_dw]
.pkt_loop:
    cmp r12,r15
    jae .update_rptr
    mov rax,r12
    and eax,1023
    mov r13d,[rbx+rax*4]
    mov eax,r13d
    and eax,0xff

    cmp eax,SDMA_OP_NOP
    jne .chk_copy
    inc r12
    jmp .pkt_loop

.chk_copy:
    cmp eax,SDMA_OP_COPY
    jne .chk_fence
    lea rax,[r12+1]
    and eax,1023
    mov r14d,[rbx+rax*4]
    inc r14d
    lea rax,[r12+3]
    and eax,1023
    mov ecx,[rbx+rax*4]
    lea rax,[r12+4]
    and eax,1023
    mov edx,[rbx+rax*4]
    shl rdx,32
    or rdx,rcx
    push rdx
    lea rax,[r12+5]
    and eax,1023
    mov ecx,[rbx+rax*4]
    lea rax,[r12+6]
    and eax,1023
    mov edx,[rbx+rax*4]
    shl rdx,32
    or rdx,rcx
    push rdx
    mov rdi,[rsp+8]
    call sim_va_to_cpu
    mov r13,rax
    mov rdi,[rsp]
    call sim_va_to_cpu
    add rsp,16
    test r13,r13
    jz .copy_adv
    test rax,rax
    jz .copy_adv
    mov rdi,rax
    mov rsi,r13
    mov ecx,r14d
    rep movsb
.copy_adv:
    add r12,7
    jmp .pkt_loop

.chk_fence:
    cmp eax,SDMA_OP_FENCE
    jne .unknown
    lea rax,[r12+1]
    and eax,1023
    mov ecx,[rbx+rax*4]
    lea rax,[r12+2]
    and eax,1023
    mov edx,[rbx+rax*4]
    shl rdx,32
    or rdx,rcx
    lea rax,[r12+3]
    and eax,1023
    mov r14d,[rbx+rax*4]
    mov rdi,rdx
    call sim_va_to_cpu
    test rax,rax
    jz .fence_adv
    mov [rax],r14d
.fence_adv:
    add r12,4
    jmp .pkt_loop

.unknown:
    inc r12
    jmp .pkt_loop

.update_rptr:
    mov [sim_sdma_rptr_dw],r12
    mov eax,[sim_sdma_rptr_hi]
    shl rax,32
    mov edx,[sim_sdma_rptr_lo]
    or rax,rdx
    mov rdi,rax
    call sim_va_to_cpu
    test rax,rax
    jz .done
    mov rdx,r12
    shl rdx,2
    mov [rax],rdx
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; sim_exec_mec0(rdi = wptr_dw)
; ----------------------------------------------------------------------------
sim_exec_mec0:
    push rbx
    push r12
    push r13
    push r14
    push r15

    test dword [sim_mec_cntl],CP_MEC_CNTL_ME1_HALT
    jnz .done
    test dword [sim_hqd_active],1
    jz .done
    test dword [sim_hqd_db_ctrl],CP_HQD_DB_ENABLE
    jz .done
    cmp dword [sim_sh_mem_config],DEFAULT_SH_MEM_CONFIG
    jne .done
    cmp dword [sim_sh_mem_bases],DEFAULT_SH_MEM_BASES
    jne .done

    mov r15,rdi
    mov eax,[sim_hqd_pq_base_hi]
    shl rax,32
    mov edx,[sim_hqd_pq_base]
    or rax,rdx
    shl rax,8
    mov rdi,rax
    call sim_va_to_cpu
    test rax,rax
    jz .done
    mov rbx,rax

    mov r12,[sim_mec_rptr_dw]
.loop:
    cmp r12,r15
    jae .update_rptr
    mov rax,r12
    and eax,1023
    mov r13d,[rbx+rax*4]
    mov ecx,r13d
    shr ecx,30
    cmp ecx,3
    jne .skip1
    mov r14d,r13d
    shr r14d,16
    and r14d,0x3fff
    mov eax,r13d
    shr eax,8
    and eax,0xff

    cmp eax,PM4_OP_INDIRECT_BUFFER
    jne .chk_relmem
    lea rax,[r12+1]
    and eax,1023
    mov ecx,[rbx+rax*4]
    and ecx,0xfffffffc
    lea rax,[r12+2]
    and eax,1023
    mov edx,[rbx+rax*4]
    shl rdx,32
    or rdx,rcx
    lea rax,[r12+3]
    and eax,1023
    mov esi,[rbx+rax*4]
    test esi,PM4_IB_VALID
    jz .next_pkt
    and esi,0x000fffff
    mov rdi,rdx
    call sim_exec_pm4_ib
    jmp .next_pkt

.chk_relmem:
    cmp eax,PM4_OP_RELEASE_MEM
    jne .next_pkt
%if NV23_M4_FAULT == 8
    jmp .next_pkt                       ; inject MEC fence timeout
%endif
    lea rax,[r12+3]
    and eax,1023
    mov ecx,[rbx+rax*4]
    lea rax,[r12+4]
    and eax,1023
    mov edx,[rbx+rax*4]
    shl rdx,32
    or rdx,rcx
    lea rax,[r12+5]
    and eax,1023
    mov ecx,[rbx+rax*4]
    lea rax,[r12+6]
    and eax,1023
    mov eax,[rbx+rax*4]
    shl rax,32
    or rax,rcx
    push rax
    sub rsp,8
    mov rdi,rdx
    call sim_va_to_cpu
    add rsp,8
    pop rcx
    test rax,rax
    jz .next_pkt
    mov [rax],rcx
    jmp .next_pkt

.skip1:
    inc r12
    jmp .loop

.next_pkt:
    lea r12,[r12+r14+2]
    jmp .loop

.update_rptr:
    mov [sim_mec_rptr_dw],r12
    mov eax,[sim_hqd_rptr_hi]
    shl rax,32
    mov edx,[sim_hqd_rptr_lo]
    or rax,rdx
    mov rdi,rax
    call sim_va_to_cpu
    test rax,rax
    jz .done
    mov [rax],r12
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; sim_exec_pm4_ib(rdi = ib_va, esi = ib_dw_len)
; ----------------------------------------------------------------------------
sim_exec_pm4_ib:
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov r12d,esi
    call sim_va_to_cpu
    test rax,rax
    jz .done
    mov rbx,rax
    xor r13d,r13d

    mov qword [sim_sh_pgm],0
    mov qword [sim_sh_karg],0
    mov dword [sim_sh_rsrc1],0
    mov dword [sim_sh_rsrc2],0
    mov dword [sim_sh_nthr_x],0

.ib_loop:
    cmp r13d,r12d
    jae .done
    mov r14d,[rbx+r13*4]
    mov eax,r14d
    shr eax,30
    cmp eax,3
    jne .ib_skip1
    mov r15d,r14d
    shr r15d,16
    and r15d,0x3fff
    mov eax,r14d
    shr eax,8
    and eax,0xff

    cmp eax,PM4_OP_SET_SH_REG
    jne .chk_disp
    mov ecx,[rbx+r13*4+4]
    add ecx,PM4_SH_REG_BASE - GC_DEFAULT_BASE0
    cmp ecx,GC_COMPUTE_PGM_LO_OFF
    jne .sh_rsrc
    mov eax,[rbx+r13*4+12]
    shl rax,32
    mov edx,[rbx+r13*4+8]
    or rax,rdx
    shl rax,8
    mov [sim_sh_pgm],rax
    jmp .ib_next
.sh_rsrc:
    cmp ecx,GC_COMPUTE_PGM_RSRC1_OFF
    jne .sh_start
    mov eax,[rbx+r13*4+8]
    mov [sim_sh_rsrc1],eax
    mov eax,[rbx+r13*4+12]
    mov [sim_sh_rsrc2],eax
    jmp .ib_next
.sh_start:
    cmp ecx,GC_COMPUTE_START_X_OFF
    jne .sh_udata
    mov eax,[rbx+r13*4+20]
    mov [sim_sh_nthr_x],eax
    jmp .ib_next
.sh_udata:
    cmp ecx,GC_COMPUTE_USER_DATA_0_OFF
    jne .ib_next
    mov eax,[rbx+r13*4+12]
    shl rax,32
    mov edx,[rbx+r13*4+8]
    or rax,rdx
    mov [sim_sh_karg],rax
    jmp .ib_next

.chk_disp:
    cmp eax,PM4_OP_DISPATCH_DIRECT
    jne .ib_next
    mov eax,[rbx+r13*4+16]
    cmp eax,COMPUTE_INITIATOR_WAVE32
    jne .ib_next
    mov edi,[rbx+r13*4+4]
    call sim_run_kernel
    jmp .ib_next

.ib_skip1:
    inc r13d
    jmp .ib_loop

.ib_next:
    lea r13d,[r13d+r15d+2]
    jmp .ib_loop

.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; sim_run_kernel(edi = dim_x)
;   Dispatches rmsnorm_kernel.inc, gemv_q8_kernel.inc, swiglu_kernel.inc, or
;   argmax_kernel.inc after verifying first 16 ISA bytes loaded in VRAM!
; ----------------------------------------------------------------------------
sim_run_kernel:
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov r12d,edi                        ; dim_x
    inc dword [sim_disp_count]

    mov rdi,[sim_sh_pgm]
    call sim_va_to_cpu
    test rax,rax
    jz .done
    mov rbx,rax                         ; code_cpu (in sim_vram_pool!)

    mov rdi,[sim_sh_karg]
    call sim_va_to_cpu
    test rax,rax
    jz .done
    mov r13,rax                         ; karg_cpu

    ; 1) Match amd_rmsnorm_code (24 bytes + requires LDS bit set in RSRC2!)
    lea rdx,[amd_rmsnorm_code]
    mov rax,[rbx]
    cmp rax,[rdx]
    jne .try_gemv
    mov rax,[rbx+8]
    cmp rax,[rdx+8]
    jne .try_gemv
    mov rax,[rbx+16]
    cmp rax,[rdx+16]
    jne .try_gemv
    test dword [sim_sh_rsrc2],(1 << COMPUTE_RSRC2_LDS_SHIFT)
    jz .done

    ; rmsnorm kernarg: +0 x, +8 w, +16 out, +24 u32 n, +28 f32 eps
    mov rdi,[r13+0]
    call sim_va_to_cpu
    mov [sim_k_p0],rax
    mov rdi,[r13+8]
    call sim_va_to_cpu
    mov [sim_k_p1],rax
    mov rdi,[r13+16]
    call sim_va_to_cpu
    mov [sim_k_p2],rax
    test rax,rax
    jz .done
    mov r14d,[r13+24]                   ; n
    movss xmm4,[r13+28]                 ; eps

    mov r8,[sim_k_p0]
    xorps xmm0,xmm0                     ; sum(x^2)
    xor ecx,ecx
.rms_sq:
    cmp ecx,r14d
    jae .rms_inv
    movss xmm1,[r8+rcx*4]
    mulss xmm1,xmm1
    addss xmm0,xmm1
    inc ecx
    jmp .rms_sq
.rms_inv:
    cvtsi2ss xmm1,r14d
    divss xmm0,xmm1                     ; mean(x^2)
    addss xmm0,xmm4                     ; + eps
    sqrtss xmm0,xmm0
    mov eax,0x3f800000
    movd xmm1,eax
    divss xmm1,xmm0                     ; inv_rms = 1 / sqrt(mean + eps)

    mov r9,[sim_k_p1]
    mov r10,[sim_k_p2]
    xor ecx,ecx
.rms_out:
    cmp ecx,r14d
    jae .rms_done
    movss xmm0,[r8+rcx*4]
    mulss xmm0,xmm1
    mulss xmm0,[r9+rcx*4]
    movss [r10+rcx*4],xmm0
    inc ecx
    jmp .rms_out
.rms_done:
%if NV23_M4_FAULT == 4
    mov eax,0x42c80000
    mov [r10+42*4],eax
%endif
    jmp .done

.try_gemv:
    ; 2) Match amd_gemv_q8_code (24 bytes to distinguish from argmax prologue!)
    lea rdx,[amd_gemv_q8_code]
    mov rax,[rbx]
    cmp rax,[rdx]
    jne .try_swiglu
    mov rax,[rbx+8]
    cmp rax,[rdx+8]
    jne .try_swiglu
    mov rax,[rbx+16]
    cmp rax,[rdx+16]
    jne .try_swiglu

    mov eax,r12d
    imul eax,[sim_sh_nthr_x]
    shr eax,3                           ; N rows
    mov [sim_gemv_N],eax
    mov eax,[r13+36]                    ; K
    mov [sim_gemv_K],eax

    mov rdi,[r13+0]
    call sim_va_to_cpu
    mov [sim_k_p0],rax                  ; Wq
    mov rdi,[r13+8]
    call sim_va_to_cpu
    mov [sim_k_p1],rax                  ; Wd
    mov rdi,[r13+16]
    call sim_va_to_cpu
    mov [sim_k_p2],rax                  ; x
    mov rdi,[r13+24]
    call sim_va_to_cpu
    mov [sim_k_p3],rax                  ; y
    test rax,rax
    jz .done

    xor r14d,r14d
.g_row:
    cmp r14d,[sim_gemv_N]
    jae .g_done
    xorps xmm0,xmm0
    mov r15d,[sim_gemv_K]
    shr r15d,5
    xor ebx,ebx
.g_blk:
    cmp ebx,r15d
    jae .g_store_row
    mov eax,r14d
    imul eax,r15d
    add eax,ebx
    mov rdx,[sim_k_p1]
    movzx edi,word [rdx+rax*2]
    call sim_f16_to_f32

    mov eax,r14d
    imul eax,[sim_gemv_K]
    mov ecx,ebx
    shl ecx,5
    add eax,ecx
    mov r8,[sim_k_p0]
    add r8,rax
    mov r9,[sim_k_p2]
    lea r9,[r9+rcx*4]

    xorps xmm2,xmm2
    xor ecx,ecx
.g_elem:
    cmp ecx,32
    jae .g_blk_done
    movsx eax,byte [r8+rcx]
    cvtsi2ss xmm3,eax
    mulss xmm3,[r9+rcx*4]
    addss xmm2,xmm3
    inc ecx
    jmp .g_elem
.g_blk_done:
    mulss xmm2,xmm1
    addss xmm0,xmm2
    inc ebx
    jmp .g_blk
.g_store_row:
    mov rdx,[sim_k_p3]
    movss [rdx+r14*4],xmm0
    inc r14d
    jmp .g_row
.g_done:
%if NV23_M4_FAULT == 5
    mov rdx,[sim_k_p3]
    mov eax,0x43480000
    mov [rdx+17*4],eax
%endif
    jmp .done

.try_swiglu:
    ; 3) Match amd_swiglu_code (24 bytes): kernarg +0 gu, +8 out, +16 u32 n
    lea rdx,[amd_swiglu_code]
    mov rax,[rbx]
    cmp rax,[rdx]
    jne .try_argmax
    mov rax,[rbx+8]
    cmp rax,[rdx+8]
    jne .try_argmax
    mov rax,[rbx+16]
    cmp rax,[rdx+16]
    jne .try_argmax

    mov rdi,[r13+0]
    call sim_va_to_cpu
    mov [sim_k_p0],rax                  ; gu
    mov rdi,[r13+8]
    call sim_va_to_cpu
    mov [sim_k_p1],rax                  ; out
    test rax,rax
    jz .done
    mov r14d,[r13+16]                   ; n

    mov r12,[sim_k_p0]
    mov r15,[sim_k_p1]
    xor ecx,ecx
.sw_loop:
    cmp ecx,r14d
    jae .sw_done
    movss xmm0,[r12+rcx*4]              ; g = gu[i]
    lea eax,[ecx+r14d]
    movss xmm1,[r12+rax*4]              ; u = gu[n + i]
    push rcx
    sub rsp,8
    call f32_swiglu_scalar              ; xmm0 = g * sigmoid(g) * u
    add rsp,8
    pop rcx
    movss [r15+rcx*4],xmm0
    inc ecx
    jmp .sw_loop
.sw_done:
%if NV23_M4_FAULT == 6
    mov eax,0x447a0000
    mov [r15+99*4],eax
%endif
    jmp .done

.try_argmax:
    ; 4) Match amd_argmax_code (24 bytes + requires LDS bit set in RSRC2!)
    lea rdx,[amd_argmax_code]
    mov rax,[rbx]
    cmp rax,[rdx]
    jne .done
    mov rax,[rbx+8]
    cmp rax,[rdx+8]
    jne .done
    mov rax,[rbx+16]
    cmp rax,[rdx+16]
    jne .done
    test dword [sim_sh_rsrc2],(1 << COMPUTE_RSRC2_LDS_SHIFT)
    jz .done

    ; argmax kernarg: +0 vin, +8 iin, +16 vout, +24 iout, +32 n, +36 stride
    mov rdi,[r13+0]
    call sim_va_to_cpu
    mov [sim_k_p0],rax                  ; vin
    mov rdi,[r13+16]
    call sim_va_to_cpu
    mov [sim_k_p1],rax                  ; vout
    mov rdi,[r13+24]
    call sim_va_to_cpu
    mov [sim_k_p2],rax                  ; iout
    test rax,rax
    jz .done
    mov r14d,[r13+32]                   ; n

    mov r8,[sim_k_p0]
    movss xmm0,[r8]                     ; best_val = vin[0]
    xor r9d,r9d                         ; best_idx = 0
    mov ecx,1
.am_loop:
    cmp ecx,r14d
    jae .am_done
    movss xmm1,[r8+rcx*4]
    ucomiss xmm1,xmm0
    jbe .am_next
    movaps xmm0,xmm1
    mov r9d,ecx
.am_next:
    inc ecx
    jmp .am_loop
.am_done:
    mov rdx,[sim_k_p1]
    movss [rdx],xmm0
    mov rdx,[sim_k_p2]
%if NV23_M4_FAULT == 7
    xor r9d,1                           ; corrupt winning token_id
%endif
    mov [rdx],r9d

.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

sim_f16_to_f32:
    mov eax,edi
    and eax,0x7fff
    test eax,eax
    jnz .normal
    mov eax,edi
    shl eax,16
    movd xmm1,eax
    ret
.normal:
    mov ecx,edi
    and ecx,0x8000
    shl ecx,16
    mov edx,edi
    shr edx,10
    and edx,0x1f
    add edx,112
    shl edx,23
    mov eax,edi
    and eax,0x03ff
    shl eax,13
    or eax,edx
    or eax,ecx
    movd xmm1,eax
    ret

%macro SIM_IP 6-*
    dw %1
    db %2, (%0 - 5), %3, %4, %5, 0
%rep (%0 - 5)
    dd %6
%rotate 1
%endrep
%endmacro

%macro NV23_M4_SIM_DATA 0
align 8, db 0
sim_ipd_template:
    dd BINARY_SIGNATURE
    dw 1, 0, 0, SIM_IPD_TEMPLATE_SIZE
    dw sim_ipd_hdr - sim_ipd_template, 0, sim_ipd_end - sim_ipd_hdr, 0
    times 7 * 8 db 0
sim_ipd_hdr:
    dd DISCOVERY_TABLE_SIGNATURE
    dw 2, sim_ipd_end - sim_ipd_hdr
    dd 0x00001032
    dw 1, 0, sim_die0 - sim_ipd_template
    times 15 * 4 db 0
    dw 0
sim_die0:
    dw 0, 12
    SIM_IP HWID_NBIF,   0,  3, 3,  2, 0x00000000, 0x00000014, 0x00000D20, 0x00010400, 0x0241B000, 0x04040000
    SIM_IP HWID_GC,     0, 10, 3,  4, 0x00001260, 0x0000A000, 0x0001C000, 0x02402C00
    SIM_IP HWID_SDMA0,  0,  5, 2,  4, 0x00001260, 0x0000A000, 0x0001C000, 0x02402C00
    SIM_IP HWID_SDMA1,  0,  5, 2,  4, 0x00001260, 0x0000A000, 0x0001C000, 0x02402C00
    SIM_IP HWID_MP0,    0, 11, 0, 12, 0x00016000, 0x00DC0000, 0x00E00000, 0x00E40000, 0x0243FC00
    SIM_IP HWID_MP1,    0, 11, 0, 12, 0x00016000, 0x00DC0000, 0x00E00000, 0x00E40000, 0x0243FC00
    SIM_IP HWID_MMHUB,  0,  2, 1,  1, 0x0001A000, 0x02408800
    SIM_IP HWID_ATHUB,  0,  2, 1,  1, 0x00000C00, 0x02408C00
    SIM_IP HWID_OSSSYS, 0,  5, 0,  3, 0x000010A0, 0x0240A000
    SIM_IP HWID_HDP,    0,  5, 0,  3, 0x00000F20, 0x0240A400
    SIM_IP HWID_SMUIO,  0, 11, 0, 10, 0x00016800, 0x00016A00, 0x00440000, 0x02401000
    SIM_IP HWID_THM,    0, 11, 0,  8, 0x00016600, 0x02400C00
sim_ipd_end:
SIM_IPD_TEMPLATE_SIZE equ (sim_ipd_end - sim_ipd_template)
%endmacro

%macro NV23_M4_SIM_BSS 0
alignb 16
sim_gc_inv_ack:     resd 1
sim_mm_inv_ack:     resd 1
sim_c2p_35:         resd 1
sim_c2p_36:         resd 1
sim_c2p_64:         resd 1
sim_c2p_67:         resd 1
sim_c2p_69:         resd 1
sim_c2p_70:         resd 1
sim_c2p_71:         resd 1
sim_c2p_81:         resd 1
sim_bl_mask:        resd 1
sim_ring_open:      resd 1
sim_cmd_count:      resd 1
sim_rlc_boot_stat:  resd 1
sim_db_aper_en:     resd 1
sim_sdma_db_range:  resd 1
sim_sdma_f32_cntl:  resd 1
sim_sdma_rb_cntl:   resd 1
sim_sdma_rb_base:   resd 1
sim_sdma_rb_base_hi: resd 1
sim_sdma_rptr_lo:   resd 1
sim_sdma_rptr_hi:   resd 1
sim_sdma_db_en:     resd 1
sim_sdma_db_off:    resd 1
sim_sdma_utcl1_cntl: resd 1
sim_sdma_utcl1_page: resd 1
sim_sdma_wptr_poll: resd 1
sim_grbm_cntl:      resd 1
sim_sh_mem_bases:   resd 1
sim_sh_mem_config:  resd 1
sim_mec_cntl:       resd 1
sim_mec_db_lo:      resd 1
sim_mec_db_hi:      resd 1
sim_hqd_active:     resd 1
sim_hqd_pq_base:    resd 1
sim_hqd_pq_base_hi: resd 1
sim_hqd_pq_ctrl:    resd 1
sim_hqd_db_ctrl:    resd 1
sim_hqd_rptr_lo:    resd 1
sim_hqd_rptr_hi:    resd 1
sim_hqd_vmid:       resd 1
sim_pq_status:      resd 1
sim_disp_count:     resd 1
sim_sh_rsrc1:       resd 1
sim_sh_rsrc2:       resd 1
sim_sh_nthr_x:      resd 1
sim_gemv_N:         resd 1
sim_gemv_K:         resd 1
sim_mp1_arg:        resd 1
sim_mp1_resp:       resd 1
sim_gfxoff_dis:     resd 1
alignb 8
sim_sdma_rptr_dw:   resq 1
sim_mec_rptr_dw:    resq 1
sim_sh_pgm:         resq 1
sim_sh_karg:        resq 1
sim_k_p0:           resq 1
sim_k_p1:           resq 1
sim_k_p2:           resq 1
sim_k_p3:           resq 1
alignb 16
sim_vram_disc:      resb DISCOVERY_TMR_SIZE
alignb 4096
sim_vram_pool:      resb SIM_VRAM_POOL_SIZE
%endmacro
