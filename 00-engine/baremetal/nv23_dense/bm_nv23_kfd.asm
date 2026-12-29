; ============================================================================
; bm_nv23_kfd.asm - Bare-Metal RDNA2 (Navi 23) KFD + Syscall Shim
;
; Replaces Linux kfd.asm + syscalls.asm when linking unmodified
; 00-engine/kernels/gfx1032/gpu_model.asm + gguf_loader.asm + tokenizer_gguf.asm
; into a zero-Linux UEFI payload at VA 0x400000.
;
; All GPU VRAM allocations have CPU VA == GPU VA (BAR0 ReBAR mapped WC at
; fb_mc_base in BOOTX64.EFI), so gpu_model.asm reads/writes m_stage, m_P,
; m_xfer, m_karg, and AMD_KD structs directly at their GPU VAs.
; Each kfd_enqueue appends a barrier-ordered GFX10.3 PM4 dispatch into a
; 256 KiB Indirect Buffer in VRAM; kfd_submit commits it via BOOTX64.EFI
; MEC HQD + RELEASE_MEM fence; kfd_wait polls the GART fence + HDP read inv.
; ============================================================================

bits 64
default rel

%include "kfd_consts.inc"
%include "navi23_m3_regs.inc"
%include "navi23_mec.inc"

%define PM4_OP_EVENT_WRITE              0x46
%define PM4_EVENT_CS_PARTIAL_FLUSH      0x00000407
; Agent-scope L0/L1/K invalidate (keeps shared L2 hot between dispatches)
%define PM4_GCR_CNTL_AGENT_INV          ((1<<7)|(1<<5)|(1<<4))

; 256 KiB PM4 Indirect Buffer = 65536 dwords (holds >1400 dispatches per batch)
%define BM_IB_BYTES                     (256 * 1024)
%define BM_IB_MAX_DW                    (BM_IB_BYTES / 4)

; Shared bm_env offsets (matches drivers/amd_navi23/navi23_os.inc)
%define ENV_GGUF_BASE                   0
%define ENV_GGUF_SIZE                   8
%define ENV_GPU_ALLOC                   16
%define ENV_GPU_DMA_COPY                24
%define ENV_GPU_SUBMIT                  32
%define ENV_GPU_WAIT_U64                40
%define ENV_GPU_FENCE_CPU               48
%define ENV_EMIT                        56
%define ENV_EMIT_SER                    64
%define ENV_VRAM_FREE                   152
%define ENV_HEAP_BASE                   224
%define ENV_HEAP_SIZE                   232
%define ENV_GC_BASE0                    240

extern bm_env_ptr, bm_fatal_abort

global g_kfd
global kfd_init, kfd_alloc, kfd_enqueue, kfd_submit, kfd_wait
global kfd_dispatch, kfd_eputs, kfd_eputu, kfd_avail_vram, parse_u64
global sys_openat_ro, sys_fstat, sys_mmap_file, sys_close, sys_mmap_anon
global bm_heap_init, bm_vram_used_bytes

section .rodata
k_kfd_tmo:      db 10,"[NV23] FATAL: GPU compute wait timed out; aborting to loader.",10,0

section .bss
alignb 64
g_kfd:              resb 256
bm_heap_cur:        resq 1
bm_heap_end:        resq 1
bm_ib_va:           resq 1
bm_ib_dw:           resq 1
bm_last_fence:      resq 1
bm_vram_allocd:     resq 1
bm_gc_base0:        resd 1
alignb 16
bm_disp_params:     resb DISP_STRUCT_SIZE

section .text

; ----------------------------------------------------------------------------
; bm_heap_init() - initialize bare-metal sys_mmap_anon bump heap from bm_env
; ----------------------------------------------------------------------------
bm_heap_init:
    mov rax,[bm_env_ptr]
    mov rcx,[rax+ENV_HEAP_BASE]
    mov rdx,[rax+ENV_HEAP_SIZE]
    mov [bm_heap_cur],rcx
    add rcx,rdx
    mov [bm_heap_end],rcx
    mov qword [bm_vram_allocd],0
    mov qword [bm_ib_va],0
    mov qword [bm_ib_dw],0
    mov qword [bm_last_fence],0
    mov edx,[rax+ENV_GC_BASE0]
    test edx,edx
    jnz .gc_ok
    mov edx,GC_DEFAULT_BASE0
.gc_ok:
    mov [bm_gc_base0],edx
    ret

bm_vram_used_bytes:
    mov rax,[bm_vram_allocd]
    ret

; ----------------------------------------------------------------------------
; Bare-metal replacements for shared/syscalls.asm
; ----------------------------------------------------------------------------
sys_openat_ro:
    test rdi,rdi
    jz .enoent
    cmp dword [rdi],'/sys'
    je .enoent
    mov eax,3
    ret
.enoent:
    mov rax,-2
    ret

sys_fstat:
    mov rax,[bm_env_ptr]
    mov rcx,[rax+ENV_GGUF_SIZE]
    mov [rsi+48],rcx
    xor eax,eax
    ret

sys_mmap_file:
    mov rax,[bm_env_ptr]
    mov rax,[rax+ENV_GGUF_BASE]
    test rax,rax
    jz .fail
    ret
.fail:
    mov rax,-12
    ret

sys_close:
    xor eax,eax
    ret

sys_mmap_anon:
    push rdi
    push rcx
    test rdi,rdi
    jnz .nz
    mov edi,4096
.nz:
    add rdi,4095
    jc .oom
    and rdi,-4096
    mov rax,[bm_heap_cur]
    mov rdx,[bm_heap_end]
    sub rdx,rax
    jb .oom
    cmp rdi,rdx
    ja .oom
    lea rcx,[rax+rdi]
    mov [bm_heap_cur],rcx
    push rax
    mov rcx,rdi
    shr rcx,3
    mov rdi,rax
    xor eax,eax
    rep stosq
    pop rax
    pop rcx
    pop rdi
    ret
.oom:
    pop rcx
    pop rdi
    mov rax,-12
    ret

; ----------------------------------------------------------------------------
; Console helpers (kfd_eputs, kfd_eputu, parse_u64)
; ----------------------------------------------------------------------------
kfd_eputs:
    push rbx
    push r12
    sub rsp,8                           ; 2 pushes + 8 -> aligned
    mov rbx,rdi
    mov rax,[bm_env_ptr]
    mov r12,[rax+ENV_EMIT]
.lp:
    movzx eax,byte [rbx]
    test al,al
    jz .done
    inc rbx
    cmp al,10
    jne .ch
    mov al,13
    call r12
    mov al,10
.ch:
    call r12
    jmp .lp
.done:
    add rsp,8
    pop r12
    pop rbx
    ret

kfd_eputu:
    push rbx
    sub rsp,32                          ; 8 (ret) + 8 (rbx) + 32 = 48 -> aligned
    mov rax,rdi
    lea rbx,[rsp+31]
    mov byte [rbx],0
    mov ecx,10
.dg:
    xor edx,edx
    div rcx
    add dl,'0'
    dec rbx
    mov [rbx],dl
    test rax,rax
    jnz .dg
    mov rdi,rbx
    call kfd_eputs
    add rsp,32
    pop rbx
    ret

parse_u64:
    xor eax,eax
.lp:
    movzx ecx,byte [rdi]
    sub cl,'0'
    cmp cl,9
    ja .done
    imul rax,rax,10
    add rax,rcx
    inc rdi
    jmp .lp
.done:
    ret

; ----------------------------------------------------------------------------
; KFD shim: kfd_init, kfd_avail_vram, kfd_alloc
; ----------------------------------------------------------------------------
kfd_init:
    push rbx
    sub rsp,16                          ; 8 (ret) + 8 (rbx) + 16 = 32 -> aligned
    mov rax,[bm_env_ptr]
    mov rcx,[rax+ENV_VRAM_FREE]
    mov [g_kfd+KFD_VRAM_SIZE],rcx
    mov dword [g_kfd+KFD_GFXV],100302
    mov dword [g_kfd+KFD_CU_NUM],28
    mov dword [g_kfd+KFD_RENDER_MINOR],128
    mov rdi,BM_IB_BYTES
    xor esi,esi
    call kfd_alloc
    test rax,rax
    js .fail
    mov [bm_ib_va],rax
    mov qword [bm_ib_dw],0
    mov qword [bm_last_fence],0
    xor eax,eax
    jmp .out
.fail:
    mov rax,-12
.out:
    add rsp,16
    pop rbx
    ret

kfd_avail_vram:
    mov rax,[bm_env_ptr]
    mov rax,[rax+ENV_VRAM_FREE]
    sub rax,[bm_vram_allocd]
    jb .zero
    ret
.zero:
    xor eax,eax
    ret

kfd_alloc:
    push rbx
    push r12
    sub rsp,8                           ; 8 (ret) + 16 + 8 = 32 -> aligned
    mov r12,rdi
    test r12,r12
    jnz .nz
    mov r12d,4096
.nz:
    add r12,4095
    jc .oom
    and r12,-4096
    mov rax,[bm_env_ptr]
    mov rdi,r12
    xor esi,esi
    call [rax+ENV_GPU_ALLOC]
    test rax,rax
    jz .oom
    add [bm_vram_allocd],r12
    jmp .out
.oom:
    mov rax,-12
.out:
    add rsp,8
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; kfd_enqueue(rdi = kd_va, rsi = karg_va, edx = grid_size_x (threads),
;             ecx = wg_size_x, r8 = lds_bytes | (grid_size_y << 32), r9d = KQ_*)
;   Translates one AQL dispatch into GFX10.3 PM4 packets in bm_ib_va.
; ----------------------------------------------------------------------------
kfd_enqueue:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,24                          ; 8 (ret) + 48 + 24 = 80 -> aligned; [rsp+0]=ib_dw

    mov r12,rdi                         ; kd_va (CPU VA == GPU VA)
    mov r13,rsi                         ; karg_va
    mov r14d,edx                        ; grid_size_x (threads)
    mov r15d,ecx                        ; wg_size_x
    mov rbx,r8                          ; lds_bytes | (grid_y << 32)
    mov ebp,r9d                         ; KQ_* flags

    mov rax,[bm_ib_dw]
    add rax,48
    cmp rax,BM_IB_MAX_DW
    jbe .room
    call kfd_submit
    test rax,rax
    js .fail
    mov edi,10000
    call kfd_wait
    test rax,rax
    js .fail

.room:
    mov r8,[bm_ib_va]
    mov r9,[bm_ib_dw]
    lea rdi,[r8+r9*4]

    ; Inter-dispatch barrier + cache acquire (keeps shared L2 hot unless KQ_SYSTEM)
    test r9,r9
    jz .first_pkt
    mov dword [rdi+0],PM4_PKT3(PM4_OP_EVENT_WRITE, 0)
    mov dword [rdi+4],PM4_EVENT_CS_PARTIAL_FLUSH
    add rdi,8
    add r9,2
    mov esi,PM4_GCR_CNTL_AGENT_INV
    test ebp,KQ_SYSTEM
    jz .do_acq
    mov esi,PM4_GCR_CNTL_FULL_FLUSH
    jmp .do_acq

.first_pkt:
    mov esi,PM4_GCR_CNTL_FULL_FLUSH

.do_acq:
    mov [rsp+0],r9
    call nv23_pm4_emit_acquire_mem_gcr
    mov r9,[rsp+0]
    add r9,PM4_ACQUIRE_MEM_DW
    mov r8,[bm_ib_va]
    lea rdi,[r8+r9*4]

    ; Populate NV23_DISPATCH_PARAMS from AMD_KD at [r12]
    lea rsi,[bm_disp_params]
    mov rax,[r12+0x10]
    add rax,r12
    mov [rsi+DISP_CODE_VA],rax
    mov [rsi+DISP_KARG_VA],r13

    mov eax,[r12+0x30]
    mov [rsi+DISP_RSRC1],eax

    mov eax,[r12+0x00]
    add eax,ebx
    add eax,511
    shr eax,9
    and eax,0x1ff
    shl eax,COMPUTE_RSRC2_LDS_SHIFT
    mov ecx,[r12+0x34]
    and ecx,~(0x1ff << COMPUTE_RSRC2_LDS_SHIFT)
    or ecx,eax
    mov [rsi+DISP_RSRC2],ecx

    mov eax,[r12+0x2c]
    mov [rsi+DISP_RSRC3],eax
    mov dword [rsi+DISP_INITIATOR],COMPUTE_INITIATOR_WAVE32

    ; 64-bit ceil(grid_size_x / wg_size_x) to avoid 32-bit overflow
    test r15,r15
    jnz .wg_ok
    mov r15d,1
.wg_ok:
    mov eax,r14d
    test rax,rax
    jnz .gx_ok
    mov rax,r15
.gx_ok:
    add rax,r15
    dec rax
    xor edx,edx
    div r15
    test rax,rax
    jnz .dx_ok
    mov eax,1
.dx_ok:
    mov [rsi+DISP_DIM_X],eax

    mov rax,rbx
    shr rax,32
    cmp eax,2
    jae .dy_ok
    mov eax,1
.dy_ok:
    mov [rsi+DISP_DIM_Y],eax
    mov dword [rsi+DISP_DIM_Z],1

    mov [rsi+DISP_NTHR_X],r15d
    mov dword [rsi+DISP_NTHR_Y],1
    mov dword [rsi+DISP_NTHR_Z],1
    mov eax,[bm_gc_base0]
    mov [rsi+DISP_GC_BASE0],eax

    mov [rsp+0],r9
    call nv23_pm4_fill_dispatch
    mov r9,[rsp+0]
    test eax,eax
    js .fail
    add r9,rax
    mov [bm_ib_dw],r9

    xor eax,eax
    jmp .out

.fail:
    mov rax,-11
.out:
    add rsp,24
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ----------------------------------------------------------------------------
; kfd_submit() -> rax = 0 ok / -11 err
; ----------------------------------------------------------------------------
kfd_submit:
    push rbx
    sub rsp,16                          ; 8 + 8 + 16 = 32 -> aligned
    mov rsi,[bm_ib_dw]
    test rsi,rsi
    jz .ok
    sfence
    mov rax,[bm_env_ptr]
    mov rdi,[bm_ib_va]
    call [rax+ENV_GPU_SUBMIT]
    test rax,rax
    jz .fail
    mov [bm_last_fence],rax
    mov qword [bm_ib_dw],0
.ok:
    xor eax,eax
    jmp .out
.fail:
    mov rax,-11
.out:
    add rsp,16
    pop rbx
    ret

; ----------------------------------------------------------------------------
; kfd_wait(edi = timeout_ms) -> rax = 0 ok; aborts to loader on timeout
; (avoids reaching gpu_forward.timeout's Linux SYS_exit_group syscall in Ring-0)
; ----------------------------------------------------------------------------
kfd_wait:
    push rbx
    sub rsp,16                          ; 8 + 8 + 16 = 32 -> aligned
    mov rsi,[bm_last_fence]
    test rsi,rsi
    jz .ok
    mov rax,[bm_env_ptr]
    mov rdi,[rax+ENV_GPU_FENCE_CPU]
    call [rax+ENV_GPU_WAIT_U64]
    test eax,eax
    jz .timeout
    mov qword [bm_last_fence],0
.ok:
    xor eax,eax
    add rsp,16
    pop rbx
    ret
.timeout:
    lea rdi,[k_kfd_tmo]
    call kfd_eputs
    jmp bm_fatal_abort

; ----------------------------------------------------------------------------
; kfd_dispatch(...) - enqueue 1 packet + submit (16-byte aligned!)
; ----------------------------------------------------------------------------
kfd_dispatch:
    sub rsp,8                           ; 8 (ret) + 8 = 16 -> aligned
    mov r9d,KQ_SIGNAL | KQ_SYSTEM
    call kfd_enqueue
    add rsp,8
    test rax,rax
    jz kfd_submit
    ret
