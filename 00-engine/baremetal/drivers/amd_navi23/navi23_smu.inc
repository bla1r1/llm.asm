; ============================================================================
; drivers/amd_navi23/navi23_smu.inc - Pure-NASM Navi 23 SMU v11.0.8 & THM Helpers
;
; Reusable across UEFI bring-up (navi23_m4.asm) and native ELF64 unit tests.
; All functions follow System V AMD64 ABI and preserve callee-saved registers.
; Requires drivers/amd_navi23/navi23_m4_regs.inc.
; ============================================================================

%ifndef NAVI23_SMU_INC
%define NAVI23_SMU_INC

; ----------------------------------------------------------------------------
; nv23_thm_decode_temp_c(edi = raw CG_MULT_THERMAL_STATUS) -> eax (temp C)
;   Extracts CTF_TEMP bits [17:9] as unsigned degrees Celsius (0..511).
; ----------------------------------------------------------------------------
nv23_thm_decode_temp_c:
    mov eax,edi
    shr eax,THM_CTF_TEMP_SHIFT
    and eax,THM_CTF_TEMP_MASK
    ret

; ----------------------------------------------------------------------------
; nv23_smu_encode_clk_arg(edi = clk_id (PPCLK_*), esi = freq_mhz) -> eax
;   Encodes the SMU v11.0.7/8 DPM frequency mailbox argument:
;     bits [31:16] = clk_id, bits [15:0] = freq_mhz.
; ----------------------------------------------------------------------------
nv23_smu_encode_clk_arg:
    mov eax,edi
    and eax,0xffff
    shl eax,16
    mov ecx,esi
    and ecx,0xffff
    or eax,ecx
    ret

; ----------------------------------------------------------------------------
; nv23_smu_resp_ok(edi = MP1_C2PMSG_90 response) -> eax (1 ok / 0 err)
; ----------------------------------------------------------------------------
nv23_smu_resp_ok:
    xor eax,eax
    cmp edi,PPSMC_RESULT_OK
    sete al
    ret

%endif
