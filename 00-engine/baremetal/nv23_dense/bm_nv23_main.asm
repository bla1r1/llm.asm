; ============================================================================
; bm_nv23_main.asm - Bare-Metal RDNA2 (Navi 23) Dense Qwen3 Engine Bridge
;
; Linked at fixed VA 0x400000 alongside unmodified 00-engine/kernels/gfx1032
; gpu_model.asm + kquant_host.asm + sm86/dense GGUF loader & BPE tokenizer.
; Parses GGUF from RAM, uploads repacked weights to RX 6600 GDDR6, populates
; BOOTX64.EFI's hal/llm_ops.inc vtable + q35_hud_metrics, and enters
; os_main_run (1280x800 split-pane Zero-App OS + live nvtop GPU HUD).
; ============================================================================

bits 64
default rel

%include "constants.inc"
%include "gpu_strings.inc"

; Shared bm_env offsets (matches drivers/amd_navi23/navi23_os.inc)
%define ENV_GGUF_BASE           0
%define ENV_GGUF_SIZE           8
%define ENV_EMIT                56
%define ENV_HUD_METRICS         144
%define ENV_VRAM_FREE           152
%define ENV_NET_INIT            200
%define ENV_LLM_OPS             208
%define ENV_OS_RUN              216

; Shared HUD metrics struct offsets (ui/tui_hud.inc)
%define HM_CTX_POS              0
%define HM_CTX_MAX              8
%define HM_CUR_TPS10            16
%define HM_PEAK_TPS10           24
%define HM_TOTAL_GEN            32
%define HM_TURNS                40
%define HM_LAYERS               48
%define HM_EXPERTS              56
%define HM_WTS_MB               64
%define HM_KV_MB                72
%define HM_INFERRING            80
%define HM_THINK_ON             84
%define HM_IS_35B               88

; hal/llm_ops.inc vtable + llm_info_t offsets
%define LLM_OPS_RESET           0
%define LLM_OPS_ENCODE          8
%define LLM_OPS_DECODE_PIECE    16
%define LLM_OPS_PREFILL         24
%define LLM_OPS_GREEDY_HEAD     32
%define LLM_OPS_DECODE_STEP     40
%define LLM_OPS_COMMIT_LAST     48
%define LLM_OPS_GET_INFO        56
%define LLM_OPS_SET_TEMP        64
%define LLM_OPS_SET_SAMPLING    72
%define LLM_OPS_SET_JSON        80

%define LLM_INFO_NAME_PTR       0
%define LLM_INFO_ARCH_PTR       8
%define LLM_INFO_CTX_POS        16
%define LLM_INFO_CTX_MAX        24
%define LLM_INFO_N_LAYERS       32
%define LLM_INFO_N_EXPERTS      40
%define LLM_INFO_TOK_IM_START   48
%define LLM_INFO_TOK_IM_END     52
%define LLM_INFO_TOK_THINK_S    56
%define LLM_INFO_TOK_THINK_E    60
%define LLM_INFO_FAMILY_ID      64
%define LLM_INFO_FLAGS          68
%define LLM_INFO_SHORT_PTR      72
%define LLM_INFO_WTS_MB         80
%define LLM_INFO_KV_MB          88
%define LLM_INFO_TOK_TR_OPEN    96
%define LLM_INFO_TOK_TR_CLOSE   100

extern g_ctx
extern gpu_model_init, gpu_forward, gpu_prefill_batch
extern gg_tokenizer_init, gg_encode_prompt, gg_im_end, gg_arch
extern bm_heap_init, bm_vram_used_bytes, kfd_eputs, kfd_eputu

global bm_nv23_entry, bm_env_ptr, bm_fatal_abort, str_len, sys_write_all, sample_temp

section .rodata
k_dummy_path:   db "model.gguf",0
k_bm_start:     db "[NV23] Initializing RDNA2 dense engine + uploading GGUF to VRAM...",10,0
k_bm_tok:       db "[NV23] Building BPE tokenizer...",10,0
k_bm_ready:     db "[NV23] Model ready on ", GPU_CARD, " VRAM! Entering llm.asm OS...",10,0
k_bm_err_init:  db "[NV23] ERROR: gpu_model_init failed rc=",0
k_bm_err_tok:   db "[NV23] ERROR: gg_tokenizer_init failed",10,0
k_bm_nl:        db 10,0
k_def_name:     db "Qwen3-Dense (RDNA2)",0
k_def_arch:     db "qwen3",0
k_def_short:    db "Qwen3",0
k_key_name:     db "general.name"
K_KEY_NAME_LEN  equ ($ - k_key_name)
k_key_arch:     db "general.architecture"
K_KEY_ARCH_LEN  equ ($ - k_key_arch)
gguf_tsize:     db 1,1,2,2,4,4,4,1,0,0,8,8,8

section .bss
alignb 16
sample_temp:    resd 1
alignb 8
bm_env_ptr:     resq 1
bm_saved_rsp:   resq 1
bm_pos:         resq 1
bm_last_pred:   resd 1
bm_tok_start:   resd 1
bm_tok_end:     resd 1
bm_tok_think_s: resd 1
bm_tok_think_e: resd 1
bm_wts_mb:      resq 1
bm_kv_mb:       resq 1
bm_model_name:  resb 64
bm_model_arch:  resb 32
bm_model_short: resb 16
alignb 16
bm_enc_buf:     resb 65536

; ============================================================================
; Entry point pinned at exact 0x400000 (.text.entry)
; RDI = pointer to q35_env in BOOTX64.EFI
; ============================================================================
section .text.entry
bm_nv23_entry:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,8                           ; 6 pushes + 8 = 56 -> aligned

    mov [bm_env_ptr],rdi
    mov [bm_saved_rsp],rsp
    fninit

    call bm_heap_init

    ; Greedy decode (matches gpu_model.asm contract)
    mov dword [sample_temp],0
    mov qword [bm_pos],0
    mov dword [bm_last_pred],0

    ; Extract general.name & general.architecture from raw GGUF header in RAM
    call bm_extract_gguf_meta

    ; Initialize dense RDNA2 model (parses GGUF, uploads weights, bakes packets)
    lea rdi,[k_bm_start]
    call kfd_eputs
    lea rdi,[k_dummy_path]
    mov esi,4096                        ; 4K context fits comfortably in 8 GiB VRAM
    xor edx,edx
    call gpu_model_init
    test rax,rax
    js .fail_init

    ; Build GGUF BPE tokenizer
    lea rdi,[k_bm_tok]
    call kfd_eputs
    call gg_tokenizer_init
    test rax,rax
    js .fail_tok

    ; Qwen3 special token IDs
    mov dword [bm_tok_start],TOK_IM_START
    mov eax,[gg_im_end]
    test eax,eax
    jg .end_ok
    mov eax,TOK_IM_END
.end_ok:
    mov [bm_tok_end],eax
    mov dword [bm_tok_think_s],TOK_THINK_START
    mov dword [bm_tok_think_e],TOK_THINK_END

    ; Compute KV cache MiB = n_layers * n_kv_heads * max_seq * head_dim * 2 * 4 / 1 MiB
    lea rbx,[g_ctx]
    mov rax,[rbx+CTX_N_LAYERS]
    imul rax,[rbx+CTX_N_KV_HEADS]
    imul rax,[rbx+CTX_MAX_SEQ]
    imul rax,[rbx+CTX_HEAD_DIM]
    shl rax,3                           ; * 2 (K+V) * 4 (FP32)
    shr rax,20
    mov [bm_kv_mb],rax

    ; Compute weights MiB = total VRAM allocated - KV
    call bm_vram_used_bytes
    shr rax,20
    sub rax,[bm_kv_mb]
    jns .wts_ok
    xor eax,eax
.wts_ok:
    mov [bm_wts_mb],rax

    ; Populate shared HUD metrics struct (ui/tui_hud.inc)
    mov r12,[bm_env_ptr]
    mov r13,[r12+ENV_HUD_METRICS]
    mov qword [r13+HM_CTX_POS],0
    mov rax,[rbx+CTX_MAX_SEQ]
    mov [r13+HM_CTX_MAX],rax
    mov rax,[rbx+CTX_N_LAYERS]
    mov [r13+HM_LAYERS],rax
    mov qword [r13+HM_EXPERTS],0
    mov dword [r13+HM_IS_35B],0
    mov rax,[bm_wts_mb]
    mov [r13+HM_WTS_MB],rax
    mov rax,[bm_kv_mb]
    mov [r13+HM_KV_MB],rax
    mov dword [r13+HM_INFERRING],0
    mov dword [r13+HM_THINK_ON],0

    ; Publish hal/llm_ops.inc vtable in BOOTX64.EFI
    mov r14,[r12+ENV_LLM_OPS]
    test r14,r14
    jz .skip_ops
    lea rcx,[bm_llm_reset]
    mov [r14+LLM_OPS_RESET],rcx
    lea rcx,[bm_llm_encode]
    mov [r14+LLM_OPS_ENCODE],rcx
    lea rcx,[bm_llm_decode_piece]
    mov [r14+LLM_OPS_DECODE_PIECE],rcx
    lea rcx,[bm_llm_prefill]
    mov [r14+LLM_OPS_PREFILL],rcx
    lea rcx,[bm_llm_greedy_head]
    mov [r14+LLM_OPS_GREEDY_HEAD],rcx
    lea rcx,[bm_llm_decode_step]
    mov [r14+LLM_OPS_DECODE_STEP],rcx
    lea rcx,[bm_llm_commit_last]
    mov [r14+LLM_OPS_COMMIT_LAST],rcx
    lea rcx,[bm_llm_get_info]
    mov [r14+LLM_OPS_GET_INFO],rcx
    lea rcx,[bm_llm_set_temp]
    mov [r14+LLM_OPS_SET_TEMP],rcx
    lea rcx,[bm_llm_set_sampling]
    mov [r14+LLM_OPS_SET_SAMPLING],rcx
    lea rcx,[bm_llm_set_json]
    mov [r14+LLM_OPS_SET_JSON],rcx
.skip_ops:

    lea rdi,[k_bm_ready]
    call kfd_eputs

    ; Bring up bare-metal NIC + DHCPv4 after weight upload
    mov rax,[bm_env_ptr]
    mov rcx,[rax+ENV_NET_INIT]
    test rcx,rcx
    jz .no_net
    call rcx
.no_net:

    ; Enter model-agnostic 1280x800 Self-Evolving Bare-Metal OS!
    mov rax,[bm_env_ptr]
    call [rax+ENV_OS_RUN]
    jmp .return

.fail_init:
    mov rbx,rax
    lea rdi,[k_bm_err_init]
    call kfd_eputs
    neg rbx
    mov rdi,rbx
    call kfd_eputu
    lea rdi,[k_bm_nl]
    call kfd_eputs
    jmp .return

.fail_tok:
    lea rdi,[k_bm_err_tok]
    call kfd_eputs

.return:
bm_fatal_abort:
    mov rsp,[bm_saved_rsp]
    add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; Utilities required by shared/tokenizer.asm & tokenizer_gguf.asm
; ============================================================================
section .text
str_len:
    mov rax,rdi
.lp:
    cmp byte [rax],0
    je .done
    inc rax
    jmp .lp
.done:
    sub rax,rdi
    ret

sys_write_all:
    push rbx
    push r12
    push r13
    mov rbx,rsi
    mov r12,rdx
    mov rax,[bm_env_ptr]
    mov r13,[rax+ENV_EMIT]
.lp:
    test r12,r12
    jz .done
    movzx eax,byte [rbx]
    inc rbx
    dec r12
    call r13
    jmp .lp
.done:
    xor eax,eax
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; Lightweight GGUF v3 header scanner for general.name & general.architecture
; ============================================================================
bm_copy_zstr:
.lp:
    mov al,[rsi]
    mov [rdi],al
    inc rsi
    inc rdi
    test al,al
    jnz .lp
    ret

bm_extract_gguf_meta:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,8

    ; Defaults
    lea rdi,[bm_model_name]
    lea rsi,[k_def_name]
    call bm_copy_zstr
    lea rdi,[bm_model_arch]
    lea rsi,[k_def_arch]
    call bm_copy_zstr

    mov rax,[bm_env_ptr]
    mov r12,[rax+ENV_GGUF_BASE]
    mov r13,[rax+ENV_GGUF_SIZE]
    test r12,r12
    jz .derive_short
    cmp r13,32
    jb .derive_short
    cmp dword [r12],'GGUF'
    jne .derive_short

    mov r14,[r12+16]                    ; n_kv
    lea rbx,[r12+24]                    ; cursor
    lea r15,[r12+r13]                   ; end

.kv_lp:
    test r14,r14
    jz .derive_short
    lea rax,[rbx+8]
    cmp rax,r15
    ja .derive_short
    mov rcx,[rbx]                       ; key_len
    add rbx,8
    mov rbp,rbx                         ; key_ptr
    add rbx,rcx
    jc .derive_short
    lea rax,[rbx+4]
    cmp rax,r15
    ja .derive_short
    mov edx,[rbx]                       ; val_type
    add rbx,4

    ; Check string metadata keys
    cmp edx,8                           ; GGUF_TYPE_STRING
    jne .skip_val
    lea rax,[rbx+8]
    cmp rax,r15
    ja .derive_short
    mov r8,[rbx]                        ; val_len
    add rbx,8
    mov r9,rbx                          ; val_ptr
    add rbx,r8
    jc .derive_short
    cmp rbx,r15
    ja .derive_short

    ; Match general.name
    cmp rcx,K_KEY_NAME_LEN
    jne .chk_arch
    push rcx
    mov rdi,rbp
    lea rsi,[k_key_name]
    repe cmpsb
    pop rcx
    jne .next_kv
    lea rdi,[bm_model_name]
    mov rsi,r9
    mov rcx,r8
    cmp rcx,48
    jbe .cp_nm
    mov ecx,48
.cp_nm:
    call .copy_ascii
    jmp .next_kv

.chk_arch:
    cmp rcx,K_KEY_ARCH_LEN
    jne .next_kv
    push rcx
    mov rdi,rbp
    lea rsi,[k_key_arch]
    repe cmpsb
    pop rcx
    jne .next_kv
    lea rdi,[bm_model_arch]
    mov rsi,r9
    mov rcx,r8
    cmp rcx,24
    jbe .cp_ar
    mov ecx,24
.cp_ar:
    call .copy_ascii
    jmp .next_kv

.skip_val:
    cmp edx,9                           ; array: stop scanning (strings are before arrays)
    je .derive_short
    cmp edx,12
    ja .derive_short
    lea rax,[gguf_tsize]
    movzx eax,byte [rax+rdx]
    add rbx,rax
    cmp rbx,r15
    ja .derive_short

.next_kv:
    dec r14
    jmp .kv_lp

.copy_ascii:
    xor eax,eax
.ca_lp:
    cmp rax,rcx
    jae .ca_end
    mov dl,[rsi+rax]
    cmp dl,32
    jb .ca_end
    cmp dl,126
    ja .ca_end
    mov [rdi+rax],dl
    inc rax
    jmp .ca_lp
.ca_end:
    mov byte [rdi+rax],0
    ret

.derive_short:
    lea rsi,[bm_model_name]
    lea rdi,[bm_model_short]
    xor ecx,ecx
.sh_lp:
    cmp ecx,12
    jae .sh_end
    mov al,[rsi+rcx]
    test al,al
    jz .sh_end
    cmp al,'-'
    je .sh_end
    cmp al,' '
    je .sh_end
    mov [rdi+rcx],al
    inc ecx
    jmp .sh_lp
.sh_end:
    mov byte [rdi+rcx],0
    test ecx,ecx
    jnz .done
    lea rdi,[bm_model_short]
    lea rsi,[k_def_short]
    call bm_copy_zstr
.done:
    add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ============================================================================
; hal/llm_ops.inc SysV-ABI Implementations
; ============================================================================
bm_llm_reset:
    mov qword [bm_pos],0
    mov dword [bm_last_pred],0
    mov rax,[bm_env_ptr]
    mov rcx,[rax+ENV_HUD_METRICS]
    mov qword [rcx+HM_CTX_POS],0
    ret

; u64 bm_llm_encode(rdi=text, rsi=len, rdx=out_ids, rcx=max_ids) -> rax=count
bm_llm_encode:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,8

    test rsi,rsi
    jz .zero
    test rcx,rcx
    jz .zero
    mov r12,rdx                         ; out_ids
    mov r13,rcx                         ; max_ids
    mov rcx,rsi
    ; Cap at 32768 B so gg_encode_plain stays in its static piece_ids buffer
    ; and never takes the Linux SYS_munmap syscall branch in Ring-0.
    cmp rcx,32768
    jbe .len_ok
    mov ecx,32768
.len_ok:
    ; Copy to NUL-terminated scratch buffer for gg_encode_prompt(raw=1, add_bos=0)
    mov rsi,rdi
    lea rdi,[bm_enc_buf]
    rep movsb
    mov byte [rdi],0

    lea rdi,[bm_enc_buf]
    mov rsi,r12
    mov rdx,r13
    mov ecx,1                           ; raw=1 (recognize special tokens, no extra wrapper)
    xor r8d,r8d
    xor r9d,r9d                         ; add_bos=0
    call gg_encode_prompt
    test rax,rax
    js .zero
    jmp .out
.zero:
    xor eax,eax
.out:
    add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; (rax=bytes_ptr, rdx=len) bm_llm_decode_piece(edi=tok_id)
bm_llm_decode_piece:
    lea rcx,[g_ctx]
    mov eax,edi
    cmp rax,[rcx+CTX_VOCAB_SIZE]
    jae .empty
    mov r8,[rcx+CTX_TOK_OFFS_PTR]
    mov r9,[rcx+CTX_TOK_BYTES_PTR]
    mov r10d,[r8+rax*4]
    mov edx,[r8+rax*4+4]
    sub edx,r10d
    lea rax,[r9+r10]
    ret
.empty:
    xor eax,eax
    xor edx,edx
    ret

; void bm_llm_prefill(rdi=ids_ptr, rsi=count)
bm_llm_prefill:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,8

    test rsi,rsi
    jz .done
    lea rcx,[g_ctx]
    mov rdx,[rcx+CTX_MAX_SEQ]
    mov rax,[bm_pos]
    cmp rax,rdx
    jae .done
    sub rdx,rax                         ; remaining context slots
    cmp rsi,rdx
    jbe .cnt_ok
    mov rsi,rdx
.cnt_ok:
    mov r12,rsi
    mov rdx,rax
    mov ecx,1                           ; compute logits on final token
    call gpu_prefill_batch
    mov [bm_last_pred],eax
    add [bm_pos],r12
    mov rax,[bm_env_ptr]
    mov rcx,[rax+ENV_HUD_METRICS]
    mov rax,[bm_pos]
    mov [rcx+HM_CTX_POS],rax
.done:
    add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; eax=tok_id bm_llm_greedy_head(void)
bm_llm_greedy_head:
    mov eax,[bm_last_pred]
    ret

; eax=tok_id bm_llm_decode_step(edi=tok_id)
bm_llm_decode_step:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,8

    lea rcx,[g_ctx]
    mov rsi,[bm_pos]
    cmp rsi,[rcx+CTX_MAX_SEQ]
    jae .at_limit
    mov edx,1
    call gpu_forward
    mov [bm_last_pred],eax
    inc qword [bm_pos]
    push rax
    mov rcx,[bm_env_ptr]
    mov rcx,[rcx+ENV_HUD_METRICS]
    mov rdx,[bm_pos]
    mov [rcx+HM_CTX_POS],rdx
    pop rax
    jmp .out
.at_limit:
    mov eax,[bm_tok_end]
.out:
    add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; void bm_llm_commit_last(edi=tok_id)
bm_llm_commit_last:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,8

    mov rsi,[bm_pos]
    xor edx,edx
    call gpu_forward
    inc qword [bm_pos]
    mov rax,[bm_env_ptr]
    mov rcx,[rax+ENV_HUD_METRICS]
    mov rax,[bm_pos]
    mov [rcx+HM_CTX_POS],rax

    add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; void bm_llm_get_info(rdi=out_llm_info_128b)
bm_llm_get_info:
    lea rsi,[g_ctx]
    lea rax,[bm_model_name]
    mov [rdi+LLM_INFO_NAME_PTR],rax
    lea rax,[bm_model_arch]
    mov [rdi+LLM_INFO_ARCH_PTR],rax
    mov rax,[bm_pos]
    mov [rdi+LLM_INFO_CTX_POS],rax
    mov rax,[rsi+CTX_MAX_SEQ]
    mov [rdi+LLM_INFO_CTX_MAX],rax
    mov rax,[rsi+CTX_N_LAYERS]
    mov [rdi+LLM_INFO_N_LAYERS],rax
    mov qword [rdi+LLM_INFO_N_EXPERTS],0
    mov eax,[bm_tok_start]
    mov [rdi+LLM_INFO_TOK_IM_START],eax
    mov eax,[bm_tok_end]
    mov [rdi+LLM_INFO_TOK_IM_END],eax
    mov eax,[bm_tok_think_s]
    mov [rdi+LLM_INFO_TOK_THINK_S],eax
    mov eax,[bm_tok_think_e]
    mov [rdi+LLM_INFO_TOK_THINK_E],eax
    mov dword [rdi+LLM_INFO_FAMILY_ID],0 ; FAM_QWEN_CHATML
    mov dword [rdi+LLM_INFO_FLAGS],1     ; has_think_tokens
    lea rax,[bm_model_short]
    mov [rdi+LLM_INFO_SHORT_PTR],rax
    mov rax,[bm_wts_mb]
    mov [rdi+LLM_INFO_WTS_MB],rax
    mov rax,[bm_kv_mb]
    mov [rdi+LLM_INFO_KV_MB],rax
    mov dword [rdi+LLM_INFO_TOK_TR_OPEN],0
    mov dword [rdi+LLM_INFO_TOK_TR_CLOSE],0
    ret

; Dense RDNA2 gpu_model.asm runs greedy decode; accept sampling setters cleanly.
bm_llm_set_temp:
bm_llm_set_sampling:
bm_llm_set_json:
    ret
