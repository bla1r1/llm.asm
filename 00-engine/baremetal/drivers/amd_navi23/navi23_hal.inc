; ============================================================================
; drivers/amd_navi23/navi23_hal.inc - Pure-NASM Navi 23 HAL Core (hal/gpu_ops.inc)
;
; Implements the pure, OS-independent Navi 23 HAL allocators, RSRC1/RSRC2
; encoders, and GFX10.3 PM4 launch IB builders behind hal/gpu_ops.inc.
; Usable verbatim by both UEFI drivers (navi23_m4.asm) and native ELF64 tests.
;
; Requires:
;   drivers/amd_navi23/navi23_m3_regs.inc
;   drivers/amd_navi23/navi23_m4_regs.inc
;   drivers/amd_navi23/navi23_mec.inc
; ============================================================================

%ifndef NAVI23_HAL_INC
%define NAVI23_HAL_INC

; ----------------------------------------------------------------------------
; nv23_hal_ctx_init(rdi = ctx*, rsi = vram_base, rdx = vram_bytes,
;                   rcx = sys_va_base, r8 = sys_cpu_base, r9 = sys_bytes)
;   -> eax (1 ok / 0 invalid)
;   Initializes VRAM and coherent GART sysmem bump pools cleanly.
; ----------------------------------------------------------------------------
nv23_hal_ctx_init:
    push rbx
    push r12
    sub rsp,8                           ; 16 + 8 = 24 -> aligned

    test rdi,rdi
    jz .bad
    test rdx,rdx
    jz .bad
    test r9,r9
    jz .bad
    test rsi,0xff                       ; VRAM base must be >= 256 B aligned
    jnz .bad
    test rcx,0xfff                      ; GART sysmem base must be 4 KiB aligned
    jnz .bad
    test r8,0xfff                       ; CPU base must be 4 KiB aligned
    jnz .bad

    ; Check vram_base + vram_bytes and sys_va_base + sys_bytes do not wrap 64-bit
    mov rax,rsi
    add rax,rdx
    jc .bad
    mov r10,rcx
    add r10,r9
    jc .bad

    mov rbx,rdi
    mov r12,rax                         ; vram_limit

    ; Zero full 128-byte HAL context
    xor eax,eax
    mov ecx,HAL_CTX_SIZE / 8
    rep stosq

    mov [rbx+HAL_VRAM_BASE],rsi
    mov [rbx+HAL_VRAM_CUR],rsi
    mov [rbx+HAL_VRAM_LIMIT],r12
    mov rax,r10
    sub rax,r9                          ; restore original sys_va_base
    mov [rbx+HAL_SYS_VA_BASE],rax
    mov [rbx+HAL_SYS_VA_CUR],rax
    mov [rbx+HAL_SYS_VA_LIMIT],r10
    mov [rbx+HAL_SYS_CPU_BASE],r8
    mov dword [rbx+HAL_GC_BASE0],GC_DEFAULT_BASE0
    mov dword [rbx+HAL_READY],1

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
; nv23_hal_alloc_ctx(rdi = ctx*, rsi = bytes, edx = flags) -> rax (gpu_va or 0)
;   Overflow-safe bump allocator matching hal/gpu_ops.inc contract:
;     flags & 2 (NV23_ALLOC_COHERENT): 4 KiB aligned GART sysmem, zero-filled
;     else:                            256 B aligned VRAM MC address
; ----------------------------------------------------------------------------
nv23_hal_alloc_ctx:
    test rdi,rdi
    jz .oom
    cmp dword [rdi+HAL_READY],0
    je .oom

    test edx,NV23_ALLOC_COHERENT
    jnz .alloc_sys

    ; --- VRAM pool (256 B aligned) ---
    mov rax,[rdi+HAL_VRAM_CUR]
    mov rcx,[rdi+HAL_VRAM_LIMIT]
    sub rcx,rax                         ; bytes left
    jb .oom
    cmp rsi,rcx                         ; check before rounding to prevent wrap!
    ja .oom
    lea r8,[rsi+255]
    and r8,-256
    jnz .vsz_ok
    mov r8d,256
.vsz_ok:
    cmp r8,rcx
    ja .oom
    lea r9,[rax+r8]
    mov [rdi+HAL_VRAM_CUR],r9
    ; Update vram_used_mb telemetry counter
    sub r9,[rdi+HAL_VRAM_BASE]
    shr r9,20
    mov [rdi+HAL_TELEM_VRAM_USED_MB],r9d
    ret

.alloc_sys:
    ; --- Coherent GART sysmem pool (4 KiB aligned, zero-filled) ---
    mov rax,[rdi+HAL_SYS_VA_CUR]
    mov rcx,[rdi+HAL_SYS_VA_LIMIT]
    sub rcx,rax                         ; bytes left
    jb .oom
    cmp rsi,rcx
    ja .oom
    lea r8,[rsi+4095]
    and r8,-4096
    jnz .ssz_ok
    mov r8d,4096
.ssz_ok:
    cmp r8,rcx
    ja .oom
    lea r9,[rax+r8]
    mov [rdi+HAL_SYS_VA_CUR],r9

    ; Zero-fill newly allocated CPU-visible sysmem region
    push rdi
    push rax
    mov r10,rax
    sub r10,[rdi+HAL_SYS_VA_BASE]
    add r10,[rdi+HAL_SYS_CPU_BASE]
    mov rdi,r10
    mov rcx,r8
    shr rcx,3
    xor eax,eax
    rep stosq
    sfence
    pop rax
    pop rdi
    ret

.oom:
    xor eax,eax
    ret

; ----------------------------------------------------------------------------
; nv23_hal_sys_va_to_cpu(rdi = ctx*, rsi = gpu_va) -> rax (cpu_ptr or 0)
;   Converts a GART VA from nv23_hal_alloc_ctx(..., NV23_ALLOC_COHERENT) into
;   its CPU virtual pointer. Returns 0 if outside the sysmem pool.
; ----------------------------------------------------------------------------
nv23_hal_sys_va_to_cpu:
    test rdi,rdi
    jz .bad
    cmp rsi,[rdi+HAL_SYS_VA_BASE]
    jb .bad
    cmp rsi,[rdi+HAL_SYS_VA_LIMIT]
    jae .bad
    mov rax,rsi
    sub rax,[rdi+HAL_SYS_VA_BASE]
    add rax,[rdi+HAL_SYS_CPU_BASE]
    ret
.bad:
    xor eax,eax
    ret

; ----------------------------------------------------------------------------
; nv23_hal_encode_rsrc1(edi = rsrc1_or_vgprs) -> eax (COMPUTE_PGM_RSRC1)
;   If bit 31 is set, passes through raw AMD_KD RSRC1_GFX10(...) unchanged.
;   Otherwise encodes Wave32 GFX10.3 RSRC1 from VGPR count in bits [15:0]
;   (8-VGPR granularity, FLOAT_MODE=0xc0 preserving f16 denormals).
; ----------------------------------------------------------------------------
nv23_hal_encode_rsrc1:
    test edi,edi
    js .raw
    mov eax,edi
    and eax,0xffff
    cmp eax,8
    jae .v_ok
    mov eax,8
.v_ok:
    add eax,7
    shr eax,3
    dec eax
    and eax,0x3f
    or eax,0xe0ac0000
    ret
.raw:
    mov eax,edi
    ret

; ----------------------------------------------------------------------------
; nv23_hal_encode_rsrc2(edi = lds_bytes) -> eax (COMPUTE_PGM_RSRC2)
;   Encodes USER_SGPR=2 (kernarg in s[0:1]), TGID_X_EN (wg id in s2), and
;   LDS_SIZE in 512-byte granules at bits [23:15].
; ----------------------------------------------------------------------------
nv23_hal_encode_rsrc2:
    mov eax,edi
    add eax,511
    shr eax,9
    and eax,0x1ff
    shl eax,COMPUTE_RSRC2_LDS_SHIFT
    or eax,0x00000084                   ; RSRC2_KARG_TGIDX
    ret

; ----------------------------------------------------------------------------
; nv23_hal_fill_launch_ctx(rdi = ctx*, rsi = ib_cpu*, rdx = code_va,
;                          rcx = kernarg_va, r8d = rsrc1_or_vgprs,
;                          r9d = lds_bytes) -> eax (NV23_LAUNCH_DW=44 or -1)
;   Emits ACQUIRE_MEM (8 dw) + Wave32 compute dispatch (36 dw) = 44 dwords
;   with default grid 1x1x1 and workgroup 256x1x1. Use nv23_hal_patch_launch
;   to patch grid_x / threads_x for other shapes.
; ----------------------------------------------------------------------------
nv23_hal_fill_launch_ctx:
    push rbx
    push r12
    push r13
    push r14
    sub rsp,DISP_STRUCT_SIZE + 8        ; 32 + 72 = 104 -> 16-byte aligned!

    test rsi,rsi
    jz .bad
    test rdx,0xff                       ; code_va must be 256-byte aligned
    jnz .bad

    mov rbx,rsi                         ; ib_cpu
    mov r12,rdx                         ; code_va
    mov r13,rcx                         ; kernarg_va
    mov r14d,GC_DEFAULT_BASE0
    test rdi,rdi
    jz .have_gc
    mov eax,[rdi+HAL_GC_BASE0]
    test eax,eax
    jz .have_gc
    mov r14d,eax
.have_gc:
    ; Populate stack NV23_DISPATCH_PARAMS at [rsp]
    mov [rsp+DISP_CODE_VA],r12
    mov [rsp+DISP_KARG_VA],r13

    mov edi,r8d
    call nv23_hal_encode_rsrc1
    mov [rsp+DISP_RSRC1],eax

    mov edi,r9d
    call nv23_hal_encode_rsrc2
    mov [rsp+DISP_RSRC2],eax

    mov dword [rsp+DISP_RSRC3],0
    mov dword [rsp+DISP_INITIATOR],COMPUTE_INITIATOR_WAVE32
    mov dword [rsp+DISP_DIM_X],1
    mov dword [rsp+DISP_DIM_Y],1
    mov dword [rsp+DISP_DIM_Z],1
    mov dword [rsp+DISP_NTHR_X],256
    mov dword [rsp+DISP_NTHR_Y],1
    mov dword [rsp+DISP_NTHR_Z],1
    mov [rsp+DISP_GC_BASE0],r14d

    ; Emit ACQUIRE_MEM (8 dw) at ib_cpu[0..7]
    mov rdi,rbx
    call nv23_pm4_emit_acquire_mem

    ; Emit SET_SH_REG + DISPATCH_DIRECT (36 dw) at ib_cpu[8..43]
    lea rdi,[rbx+PM4_ACQUIRE_MEM_DW*4]
    mov rsi,rsp
    call nv23_pm4_fill_dispatch
    test eax,eax
    js .bad
    add eax,PM4_ACQUIRE_MEM_DW          ; 44 dwords = NV23_LAUNCH_DW
    jmp .out
.bad:
    mov eax,-1
.out:
    add rsp,DISP_STRUCT_SIZE + 8
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; nv23_hal_patch_launch(rdi = ib_cpu*, esi = grid_x, edx = threads_x)
;   Patches workgroup grid_x (if esi != 0) and block size threads_x (if edx != 0)
;   into an IB previously built by nv23_hal_fill_launch_ctx.
; ----------------------------------------------------------------------------
nv23_hal_patch_launch:
    test esi,esi
    jz .chk_thr
    mov [rdi+NV23_LAUNCH_GRID_X*4],esi
.chk_thr:
    test edx,edx
    jz .done
    mov [rdi+NV23_LAUNCH_THREADS_X*4],edx
.done:
    ret

%endif
