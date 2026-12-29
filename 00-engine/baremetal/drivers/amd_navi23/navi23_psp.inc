; ============================================================================
; drivers/amd_navi23/navi23_psp.inc - Pure x86-64 NASM PSP v11.0.12 builders
;
; Builds exact psp_gfx_cmd_resp (1024 B) and psp_gfx_rb_frame (64 B) records
; matching Linux drivers/gpu/drm/amd/amdgpu/psp_gfx_if.h & amdgpu_psp.c.
; Zero UEFI or OS dependencies. Standard SysV x86-64 ABI.
; ============================================================================

; Internal helper: zero 1024-byte cmd_resp buffer and set buf_size/version/cmd_id.
; rdi = cmd_buf, eax = cmd_id (preserves rdi, clobbers rcx, rax)
nv23_psp_cmd_init:
    push rdi
    push rax
    xor eax,eax
    mov ecx,PSP_CMD_RESP_SIZE/8
    rep stosq
    pop rax
    pop rdi
    mov dword [rdi+PSP_CMD_BUF_SIZE_OFF],PSP_CMD_RESP_SIZE
    mov dword [rdi+PSP_CMD_BUF_VER_OFF],PSP_GFX_CMD_BUF_VERSION
    mov [rdi+PSP_CMD_ID_OFF],eax
    ret

; nv23_psp_build_load_toc(rdi = cmd_buf, rsi = toc_mc_addr, edx = toc_size)
nv23_psp_build_load_toc:
    mov eax,PSP_CMD_LOAD_TOC
    call nv23_psp_cmd_init
    mov [rdi+PSP_TOC_ADDR_LO],esi
    mov rax,rsi
    shr rax,32
    mov [rdi+PSP_TOC_ADDR_HI],eax
    mov [rdi+PSP_TOC_SIZE],edx
    ret

; nv23_psp_build_setup_tmr(rdi = cmd_buf, rsi = tmr_mc, rdx = tmr_pa, ecx = tmr_size)
nv23_psp_build_setup_tmr:
    mov eax,PSP_CMD_SETUP_TMR
    push rcx
    call nv23_psp_cmd_init
    pop rcx
    mov [rdi+PSP_TMR_ADDR_LO],esi
    mov rax,rsi
    shr rax,32
    mov [rdi+PSP_TMR_ADDR_HI],eax
    mov [rdi+PSP_TMR_SIZE],ecx
    mov dword [rdi+PSP_TMR_FLAGS],PSP_TMR_FLAG_VIRT_PHY_ADDR
    mov [rdi+PSP_TMR_SYS_LO],edx
    mov rax,rdx
    shr rax,32
    mov [rdi+PSP_TMR_SYS_HI],eax
    ret

; nv23_psp_build_load_asd(rdi = cmd_buf, rsi = asd_mc_addr, edx = asd_size)
nv23_psp_build_load_asd:
    mov eax,PSP_CMD_LOAD_ASD
    call nv23_psp_cmd_init
    mov [rdi+PSP_TA_APP_LO],esi
    mov rax,rsi
    shr rax,32
    mov [rdi+PSP_TA_APP_HI],eax
    mov [rdi+PSP_TA_APP_LEN],edx
    ret

; nv23_psp_build_load_ip_fw(rdi = cmd_buf, rsi = fw_mc, edx = fw_size, ecx = fw_type)
nv23_psp_build_load_ip_fw:
    mov eax,PSP_CMD_LOAD_IP_FW
    push rcx
    call nv23_psp_cmd_init
    pop rcx
    mov [rdi+PSP_IPFW_ADDR_LO],esi
    mov rax,rsi
    shr rax,32
    mov [rdi+PSP_IPFW_ADDR_HI],eax
    mov [rdi+PSP_IPFW_SIZE],edx
    mov [rdi+PSP_IPFW_TYPE],ecx
    ret

; nv23_psp_build_autoload_rlc(rdi = cmd_buf)
nv23_psp_build_autoload_rlc:
    mov eax,PSP_CMD_AUTOLOAD_RLC
    jmp nv23_psp_cmd_init

; nv23_psp_build_destroy_tmr(rdi = cmd_buf)
nv23_psp_build_destroy_tmr:
    mov eax,PSP_CMD_DESTROY_TMR
    jmp nv23_psp_cmd_init

; nv23_psp_build_rb_frame(rdi = frame_ptr, rsi = cmd_mc, rdx = fence_mc, ecx = fence_val)
; Populates a 64-byte psp_gfx_rb_frame for the KM (GPCOM) ring (VMID 0).
nv23_psp_build_rb_frame:
    push rdi
    push rcx
    xor eax,eax
    mov ecx,PSP_RB_FRAME_SIZE/8
    rep stosq
    pop rcx
    pop rdi
    mov [rdi+PSP_RBF_CMD_LO],esi
    mov rax,rsi
    shr rax,32
    mov [rdi+PSP_RBF_CMD_HI],eax
    mov dword [rdi+PSP_RBF_CMD_SIZE],PSP_CMD_RESP_SIZE
    mov [rdi+PSP_RBF_FENCE_LO],edx
    mov rax,rdx
    shr rax,32
    mov [rdi+PSP_RBF_FENCE_HI],eax
    mov [rdi+PSP_RBF_FENCE_VAL],ecx
    ret
