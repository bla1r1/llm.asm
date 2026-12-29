; ============================================================================
; drivers/amd_navi23/navi23_os.inc - Post-ExitBootServices Navi 23 OS Driver
;
; Thin OS-mode transport wrapper that reuses the EXACT shared Navi 23 M2-M4
; bring-up code directly (zero duplicated B5-B8 / PSP / GPUVM / SDMA / MEC):
;   - drivers/amd_navi23/navi23_b0_b6.inc  (B5 GPUVM/HDP, B6 PSP, DESTROY_TMR)
;   - drivers/amd_navi23/navi23_engines.inc (B7 SDMA0 v5.2, B8 MEC HQD, teardown)
;
; Pre-ExitBootServices:
;   load_nv23_payloads     - loads \NV23\{SOS,TA,SMC,RLC,MEC,SDMA}.BIN from ESP,
;                            loads GGUF from \MODEL.GGUF (or BlockIO ASMLGGUF)
;                            with full overflow/bounds checks and leak-free cleanup,
;                            allocates 40 MiB arena, 2 MiB DMA, 128 MiB RAM heap.
;   nv23_fixup_bar_lengths - fills EDK2-compressed BAR2/BAR5 lengths + MEM|BM.
;
; Post-ExitBootServices:
;   gpu_probe              - IP_DISCOVERY -> map 8 GiB BAR0 WC at fb_mc_base
;                            (CPU VA == GPU VA) -> shared step_b5_gpuvm ->
;                            shared step_b6_psp_boot -> shared nv23_sdma0_bringup
;                            -> shared nv23_mec0_bringup -> SMU handshake ->
;                            launches nv23_dense_bm.bin at VA 0x400000 -> os_main_run.
; ============================================================================

%define NV23_OS_MODE            1
%define NV23_STAGE_STR          'OS'
%define NV23_NEED_BAR0_WR       1
%define DMA_ARENA_PAGES         512             ; 2 MiB DMA arena (< 4 GiB)

%macro NV23_STALL_US 0
    call nv23_delay_us
%endmacro

%include "drivers/amd_navi23/navi23_regs.inc"
%include "drivers/amd_navi23/navi23_m2_regs.inc"
%include "drivers/amd_navi23/navi23_m3_regs.inc"
%include "drivers/amd_navi23/navi23_m4_regs.inc"
%include "drivers/amd_navi23/navi23_discovery.inc"
%include "drivers/amd_navi23/navi23_gpuvm.inc"
%include "drivers/amd_navi23/navi23_psp.inc"
%include "drivers/amd_navi23/navi23_ucode.inc"
%include "drivers/amd_navi23/navi23_sdma.inc"
%include "drivers/amd_navi23/navi23_mec.inc"
%include "drivers/amd_navi23/navi23_smu.inc"

%define NV23_OS_SUPER_OFF       0x06800000      ; 104 MiB fixed superblock offset
%define NV23_OS_READ_CHUNK      (2 * 1024 * 1024)
%define NV23_OS_HEAP_PAGES      32768           ; 128 MiB RAM heap for tokenizer
%define NV23_OS_HEAP_BYTES      (NV23_OS_HEAP_PAGES * 4096)

; OS extensions in the 2 MiB DMA arena (past DMA_OFF_FW_PRI + 512 KiB = 0xa0000)
%define DMA_OFF_SDMA0_RING      0x0a0000        ; 4 KiB SDMA0 ring (1024 dw)
%define DMA_OFF_SDMA0_WB        0x0a2000        ; 4 KiB (+0 RPTR, +40 WPTR, +80 FENCE)
%define DMA_OFF_MEC_MQD         0x0a4000        ; 4 KiB (2 KiB v10_compute_mqd)
%define DMA_OFF_MEC_PQ          0x0a6000        ; 4 KiB MEC PQ ring (1024 dw)
%define DMA_OFF_MEC_EOP         0x0a8000        ; 4 KiB MEC EOP buffer
%define DMA_OFF_MEC_WB          0x0aa000        ; 4 KiB (+0 RPTR, +40 WPTR, +80 FENCE)

; Context0 flat GART VAs (within 0x000000..0x1fffff, disjoint from PSP 0x0..0x17ffff)
%define GART_VA_SDMA0_RING      0x010000
%define GART_VA_SDMA0_RPTR      0x011000
%define GART_VA_SDMA0_WPTR      0x011040
%define GART_VA_SDMA0_FENCE     0x011080
%define GART_VA_MEC_MQD         0x012000
%define GART_VA_MEC_PQ          0x013000
%define GART_VA_MEC_EOP         0x014000
%define GART_VA_MEC_RPTR        0x015000
%define GART_VA_MEC_WPTR        0x015040
%define GART_VA_MEC_FENCE       0x015080

; Extra GART hook invoked inside shared step_b5_gpuvm (r12=dma_cpu, r13=dma_dev)
%macro NV23_EXTRA_GART_HOOK 0
%macro _OS_GMAP 2
    mov rdi,r12
    mov esi,GART_NUM_PAGES
    mov edx,%1
    lea rcx,[r13+%2]
    mov r8,NV23_PTE_SYSMEM_RWX
    call nv23_gart_map
    test eax,eax
    jz .fail_vm
%endmacro
    _OS_GMAP GART_VA_SDMA0_RING, DMA_OFF_SDMA0_RING
    _OS_GMAP GART_VA_SDMA0_RPTR, DMA_OFF_SDMA0_WB
    _OS_GMAP GART_VA_MEC_MQD,    DMA_OFF_MEC_MQD
    _OS_GMAP GART_VA_MEC_PQ,     DMA_OFF_MEC_PQ
    _OS_GMAP GART_VA_MEC_EOP,    DMA_OFF_MEC_EOP
    _OS_GMAP GART_VA_MEC_RPTR,   DMA_OFF_MEC_WB
%endmacro

; Reuse shared B5-B6 (GPUVM/HDP + PSP v11.0.12 + DESTROY_TMR) & B7-B8 (SDMA/MEC)
%include "drivers/amd_navi23/navi23_b0_b6.inc"
%include "drivers/amd_navi23/navi23_engines.inc"

; ============================================================================
; Pre-ExitBootServices: Load 6 RX 6600 firmware files + GGUF model + RAM pools
; ============================================================================
load_nv23_payloads:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,8

    ; 1. Read all 6 signed dimgrey_cavefish firmware blobs into shared fw_*_buf
    ;    (BSS lives in EfiLoaderData, already allocated with the image.)
    lea rdi,[k_nv23_p_sos]
    lea rsi,[fw_sos_buf]
    mov edx,FW_MAX_SOS
    call nv23_efi_read_file
    test eax,eax
    jz fail
    mov [fw_sos_len],eax

    lea rdi,[k_nv23_p_ta]
    lea rsi,[fw_ta_buf]
    mov edx,FW_MAX_TA
    call nv23_efi_read_file
    test eax,eax
    jz fail
    mov [fw_ta_len],eax

    lea rdi,[k_nv23_p_smc]
    lea rsi,[fw_smc_buf]
    mov edx,FW_MAX_SMC
    call nv23_efi_read_file
    test eax,eax
    jz fail
    mov [fw_smc_len],eax

    lea rdi,[k_nv23_p_rlc]
    lea rsi,[fw_rlc_buf]
    mov edx,FW_MAX_RLC
    call nv23_efi_read_file
    test eax,eax
    jz fail
    mov [fw_rlc_len],eax

    lea rdi,[k_nv23_p_mec]
    lea rsi,[fw_mec_buf]
    mov edx,FW_MAX_MEC
    call nv23_efi_read_file
    test eax,eax
    jz fail
    mov [fw_mec_len],eax

    lea rdi,[k_nv23_p_sdma]
    lea rsi,[fw_sdma_buf]
    mov edx,FW_MAX_SDMA
    call nv23_efi_read_file
    test eax,eax
    jz fail
    mov [fw_sdma_len],eax

    ; Parse all 6 firmware containers upfront (matching M2-M4 B3)
    lea rdi,[fw_sos_buf]
    mov esi,[fw_sos_len]
    lea rdx,[sos_info]
    call nv23_parse_sos_fw
    test eax,eax
    jnz fail

    lea rdi,[fw_ta_buf]
    mov esi,[fw_ta_len]
    lea rdx,[asd_item]
    call nv23_parse_ta_fw
    test eax,eax
    jnz fail

    lea rdi,[fw_smc_buf]
    mov esi,[fw_smc_len]
    lea rdx,[smc_item]
    call nv23_parse_smc_fw
    test eax,eax
    jz fail

    lea rdi,[fw_rlc_buf]
    mov esi,[fw_rlc_len]
    lea rdx,[rlc_items]
    mov ecx,MAX_RLC_ITEMS
    call nv23_parse_rlc_fw
    test eax,eax
    jle fail
    mov [rlc_item_cnt],eax

    lea rdi,[fw_mec_buf]
    mov esi,[fw_mec_len]
    lea rdx,[mec_items]
    call nv23_parse_mec_fw
    test eax,eax
    jle fail
    mov [mec_item_cnt],eax

    lea rdi,[fw_sdma_buf]
    mov esi,[fw_sdma_len]
    lea rdx,[sdma_items]
    call nv23_parse_sdma_fw
    test eax,eax
    jle fail
    mov [sdma_item_cnt],eax

    say k_nv23_fw_ok

    ; 2. Allocate 40 MiB engine arena (mapped at VA 0x400000 in build_tables)
    xor edi,edi
    mov esi,2
    mov edx,Q35_ARENA_PAGES
    lea rcx,[q35_arena_pa]
    boot_call 40
    checked

    ; 3. Allocate 2 MiB DMA arena below 4 GiB for PSP/SDMA/MEC rings
    mov eax,0xfffff000
    mov [dma_cpu],rax
    mov edi,1                           ; AllocateMaxAddress (< 4 GiB)
    mov esi,2
    mov edx,DMA_ARENA_PAGES
    lea rcx,[dma_cpu]
    boot_call 40
    checked
    mov rax,[dma_cpu]
    mov [dma_dev],rax                   ; identity PA == device addr (no IOMMU)
    mov rdi,rax
    xor eax,eax
    mov ecx,DMA_ARENA_BYTES / 8
    rep stosq

    ; 4. Allocate 128 MiB RAM heap for dense GGUF tokenizer & host tables
    xor edi,edi
    mov esi,2
    mov edx,NV23_OS_HEAP_PAGES
    lea rcx,[nv23_heap_pa]
    boot_call 40
    checked

    ; 5. Load GGUF model: first try \MODEL.GGUF on ESP, else BlockIO ASMLGGUF
    mov qword [q35_gguf_pa],0
    mov qword [q35_gguf_size],0
    mov qword [q35_ple_pa],0
    mov qword [q35_ple_size],0
    mov qword [q35_ple_nseg],0

    call nv23_try_load_esp_gguf
    test eax,eax
    jnz .gguf_ok
    call nv23_try_load_blockio_gguf
    test eax,eax
    jz fail

.gguf_ok:
    mov rdi,[q35_gguf_pa]
    cmp dword [rdi],'GGUF'
    jne fail
    call nv23_gguf_name_to_http
    say k_q35_loaded

    ; Close ESP root volume cleanly
    mov rdi,[volume]
    mov rax,[rdi+16]
    call efi_call

    add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; nv23_efi_read_file(rdi = utf16_path, rsi = dst, edx = max_bytes) -> eax = bytes or 0
nv23_efi_read_file:
    push rbx
    push r12
    push r13
    push r14
    sub rsp,8
    mov r12,rsi
    mov r13d,edx

    mov rdx,rdi                         ; path
    mov rdi,[volume]
    lea rsi,[file_handle]
    mov ecx,1                           ; EFI_FILE_MODE_READ
    xor r8d,r8d
    mov rax,[rdi+8]                     ; Open
    call efi_call
    test rax,rax
    js .fail

    mov qword [io_len],512
    mov rdi,[file_handle]
    lea rsi,[file_info_guid]
    lea rdx,[io_len]
    lea rcx,[file_info]
    mov rax,[rdi+64]                    ; GetInfo
    call efi_call
    test rax,rax
    js .close_fail

    mov r14,[file_info+8]               ; FileSize
    test r14,r14
    jz .close_fail
    cmp r14,r13
    ja .close_fail

    xor ebx,ebx
.rd:
    cmp rbx,r14
    jae .ok
    mov rax,r14
    sub rax,rbx
    cmp rax,1048576
    jbe .ch
    mov eax,1048576
.ch:
    mov [io_len],rax
    mov rdi,[file_handle]
    lea rsi,[io_len]
    lea rdx,[r12+rbx]
    mov rax,[rdi+32]                    ; Read
    call efi_call
    test rax,rax
    js .close_fail
    mov rax,[io_len]
    test rax,rax
    jz .close_fail
    add rbx,rax
    jmp .rd
.ok:
    mov rdi,[file_handle]
    mov rax,[rdi+16]                    ; Close
    call efi_call
    mov eax,r14d
    jmp .out
.close_fail:
    mov rdi,[file_handle]
    mov rax,[rdi+16]
    call efi_call
.fail:
    xor eax,eax
.out:
    add rsp,8
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; Helper: free partially-loaded q35_gguf_pa and clear size/pa
nv23_free_gguf_alloc:
    push rbx
    mov rdi,[q35_gguf_pa]
    test rdi,rdi
    jz .done
    mov rsi,[q35_gguf_pages]
    test rsi,rsi
    jz .clr
    boot_call 48                        ; FreePages(Memory, Pages)
.clr:
    mov qword [q35_gguf_pa],0
    mov qword [q35_gguf_size],0
    mov qword [q35_gguf_pages],0
.done:
    pop rbx
    ret

; Try loading \MODEL.GGUF from ESP root volume (overflow/leak-safe)
nv23_try_load_esp_gguf:
    push rbx
    push r12
    push r13
    push r14
    sub rsp,8

    mov rdi,[volume]
    lea rsi,[file_handle]
    lea rdx,[k_nv23_model_path]
    mov ecx,1
    xor r8d,r8d
    mov rax,[rdi+8]
    call efi_call
    test rax,rax
    js .not_found

    mov qword [io_len],512
    mov rdi,[file_handle]
    lea rsi,[file_info_guid]
    lea rdx,[io_len]
    lea rcx,[file_info]
    mov rax,[rdi+64]
    call efi_call
    test rax,rax
    js .close_fail

    mov r14,[file_info+8]               ; FileSize
    cmp r14,4096
    jb .close_fail
    mov rdx,r14
    add rdx,4095
    jc .close_fail                      ; reject 64-bit size overflow
    shr rdx,12
    mov [q35_gguf_pages],rdx
    mov [q35_gguf_size],r14

    say k_nv23_load_esp
    mov rax,r14
    shr rax,20
    call print_dec
    say k_q35_mib
    call nl

    mov rdx,[q35_gguf_pages]
    xor edi,edi
    mov esi,2
    lea rcx,[q35_gguf_pa]
    boot_call 40
    test rax,rax
    js .alloc_fail

    mov r12,[q35_gguf_pa]
    xor ebx,ebx
.rd:
    cmp rbx,r14
    jae .ok
    mov rax,r14
    sub rax,rbx
    cmp rax,NV23_OS_READ_CHUNK
    jbe .ch
    mov eax,NV23_OS_READ_CHUNK
.ch:
    mov [io_len],rax
    mov rdi,[file_handle]
    lea rsi,[io_len]
    lea rdx,[r12+rbx]
    mov rax,[rdi+32]
    call efi_call
    test rax,rax
    js .close_fail
    mov rax,[io_len]
    test rax,rax
    jz .close_fail
    add rbx,rax
    jmp .rd
.ok:
    mov rdi,[file_handle]
    mov rax,[rdi+16]
    call efi_call
    mov eax,1
    jmp .out
.alloc_fail:
    mov qword [q35_gguf_pa],0
    mov qword [q35_gguf_size],0
    mov qword [q35_gguf_pages],0
.close_fail:
    call nv23_free_gguf_alloc
    mov rdi,[file_handle]
    mov rax,[rdi+16]
    call efi_call
.not_found:
    xor eax,eax
.out:
    add rsp,8
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; Fallback: scan EFI_BLOCK_IO_PROTOCOL devices for 104 MiB "ASMLGGUF" superblock
; Validates alignment, 64-bit disk bounds, frees handle buffer and partial alloc.
nv23_try_load_blockio_gguf:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,8

    mov qword [q35_bio_handles],0
    mov edi,2                           ; ByProtocol
    lea rsi,[block_io_guid]
    xor edx,edx
    lea rcx,[q35_bio_cnt]
    lea r8,[q35_bio_handles]
    boot_call 312                       ; LocateHandleBuffer
    test rax,rax
    js .not_found

    xor ebx,ebx
.bio_lp:
    cmp rbx,[q35_bio_cnt]
    jae .not_found
    mov rax,[q35_bio_handles]
    mov rdi,[rax+rbx*8]
    lea rsi,[block_io_guid]
    lea rdx,[protocol]
    boot_call 152
    test rax,rax
    js .bio_nxt

    mov r12,[protocol]                  ; BlockIO*
    mov r13,[r12+8]                     ; Media*
    cmp byte [r13+5],0                  ; MediaPresent
    je .bio_nxt
    mov r14d,[r13+12]                   ; BlockSize
    test r14d,r14d
    jz .bio_nxt
    cmp r14d,4096
    ja .bio_nxt

    mov eax,NV23_OS_SUPER_OFF
    xor edx,edx
    div r14
    cmp rax,[r13+24]                    ; LastBlock
    jae .bio_nxt

    mov rdi,r12
    mov esi,[r13+0]                     ; MediaId
    mov rdx,rax                         ; LBA
    mov rcx,4096
    lea r8,[q35_sb_buf]
    mov rax,[r12+24]                    ; ReadBlocks
    call efi_call
    test rax,rax
    js .bio_nxt

    mov rax,'ASMLGGUF'
    cmp [q35_sb_buf],rax
    jne .bio_nxt

    mov r15,[q35_sb_buf+8]              ; gguf_size
    mov rbp,[q35_sb_buf+16]             ; gguf_off
    cmp r15,4096
    jb .bio_nxt

    ; Verify gguf_off is BlockSize-aligned and gguf_off + gguf_size fits disk
    mov rax,rbp
    xor edx,edx
    div r14
    test edx,edx
    jnz .bio_nxt                        ; misaligned offset
    mov [q35_cur_lba],rax

    mov rax,rbp
    add rax,r15
    jc .bio_nxt                         ; 64-bit wrap on gguf_off + gguf_size
    mov rcx,[r13+24]                    ; LastBlock
    inc rcx
    jc .bio_nxt
    push rax
    mov rax,rcx
    mul r14                             ; rdx:rax = total disk bytes
    mov rcx,rax
    pop rax
    test rdx,rdx
    jnz .size_ok                        ; disk >= 2^64 bytes
    cmp rax,rcx
    ja .bio_nxt                         ; payload extends past end of media
.size_ok:
    mov rdx,r15
    add rdx,4095
    jc .bio_nxt                         ; 64-bit wrap on page count
    shr rdx,12
    mov [q35_gguf_pages],rdx
    mov [q35_gguf_size],r15
    mov [q35_gguf_off],rbp

    say k_q35_loading
    mov rax,r15
    shr rax,20
    call print_dec
    say k_q35_mib
    call nl

    mov rdx,[q35_gguf_pages]
    xor edi,edi
    mov esi,2
    lea rcx,[q35_gguf_pa]
    boot_call 40
    test rax,rax
    js .read_fail

    mov rbp,[q35_gguf_pa]               ; dst
    mov rbx,r15                         ; remaining
.blk_rd:
    test rbx,rbx
    jz .found
    mov rcx,rbx
    cmp rcx,NV23_OS_READ_CHUNK
    jbe .blk_sz
    mov ecx,NV23_OS_READ_CHUNK
.blk_sz:
    lea rax,[rcx+r14-1]
    xor edx,edx
    div r14
    mov [q35_chunk_blks],rax
    imul rcx,rax,1
    imul rcx,r14                        ; aligned read bytes
    mov [q35_chunk_act],rcx

    ; Note: buffer was rounded up to 4 KiB pages (>= BlockSize <= 4096)
    mov rdi,r12
    mov esi,[r13+0]
    mov rdx,[q35_cur_lba]
    mov r8,rbp
    mov rax,[r12+24]
    call efi_call
    test rax,rax
    js .read_fail

    mov rax,[q35_chunk_blks]
    add [q35_cur_lba],rax
    mov rax,[q35_chunk_act]
    add rbp,rax
    cmp rbx,rax
    jbe .found
    sub rbx,rax
    jmp .blk_rd

.read_fail:
    call nv23_free_gguf_alloc
    jmp .not_found

.bio_nxt:
    inc rbx
    jmp .bio_lp

.found:
    mov r12d,1
    jmp .free_handles
.not_found:
    xor r12d,r12d
.free_handles:
    mov rdi,[q35_bio_handles]
    test rdi,rdi
    jz .out
    boot_call 72                        ; FreePool(handles)
    mov qword [q35_bio_handles],0
.out:
    mov eax,r12d
    add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; Copy general.name from GGUF in RAM into q35_model_name for /v1/models
nv23_gguf_name_to_http:
    push rbx
    push r12
    push r13
    push r14
    push r15
    sub rsp,8                           ; 5 pushes + 8 = 48 -> aligned
    mov r12,[q35_gguf_pa]
    mov r13,[q35_gguf_size]
    cmp r13,32
    jb .done
    mov r14,[r12+16]                    ; n_kv
    lea rbx,[r12+24]
    lea r15,[r12+r13]
.lp:
    test r14,r14
    jz .done
    lea rax,[rbx+8]
    cmp rax,r15
    ja .done
    mov rcx,[rbx]
    add rbx,8
    mov rsi,rbx
    add rbx,rcx
    jc .done
    lea rax,[rbx+4]
    cmp rax,r15
    ja .done
    mov edx,[rbx]
    add rbx,4
    cmp edx,8
    jne .skip
    lea rax,[rbx+8]
    cmp rax,r15
    ja .done
    mov r8,[rbx]
    add rbx,8
    mov r9,rbx
    add rbx,r8
    jc .done
    cmp rbx,r15
    ja .done
    cmp rcx,12
    jne .nxt
    lea rdi,[k_nv23_gg_name]
    push rcx
    repe cmpsb
    pop rcx
    jne .nxt
    lea rdi,[q35_model_name]
    mov rcx,r8
    cmp rcx,Q35_MODEL_NAME_MAX
    jbe .cp
    mov ecx,Q35_MODEL_NAME_MAX
.cp:
    xor eax,eax
.cpl:
    cmp rax,rcx
    jae .cpe
    mov dl,[r9+rax]
    cmp dl,32
    jb .cpe
    cmp dl,126
    ja .cpe
    cmp dl,'"'
    je .sub
    cmp dl,'\'
    jne .st
.sub:
    mov dl,'_'
.st:
    mov [rdi+rax],dl
    inc rax
    jmp .cpl
.cpe:
    mov byte [rdi+rax],0
    test eax,eax
    jz .done
    lea rdi,[q35_model_name]
    call http_set_model_name
    jmp .done
.skip:
    cmp edx,9
    je .done
    cmp edx,12
    ja .done
    lea rax,[q35_gguf_tsize]
    movzx eax,byte [rax+rdx]
    add rbx,rax
    cmp rbx,r15
    ja .done
.nxt:
    dec r14
    jmp .lp
.done:
    add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ----------------------------------------------------------------------------
; nv23_fixup_bar_lengths - runs before build_tables.
; EDK2 compresses 64-bit BAR indices in PciIo.GetBarAttributes, leaving
; bar_lengths[2] (Doorbell) and bar_lengths[5] (MMIO) zero.
; ----------------------------------------------------------------------------
nv23_fixup_bar_lengths:
    push rbx
    push r12
    push r13
    lea r12,[pci_list]
    lea r13,[bar_lengths]
    mov ebx,[pci_count]
.dev:
    test ebx,ebx
    jz .done
    mov eax,[r12+4]
    call gpu_match_pci_id
    test rax,rax
    jz .next
    cmp qword [r12+8],0
    je .b2
    cmp qword [r13+8],0
    jne .b2
    mov rax,0x200000000                 ; 8 GiB VRAM fallback
    mov [r13+8],rax
.b2:
    cmp qword [r12+24],0
    je .b5
    cmp qword [r13+24],0
    jne .b5
    mov qword [r13+24],0x01000000       ; 16 MiB Doorbell BAR2
.b5:
    cmp qword [r12+48],0
    je .bm
    cmp qword [r13+48],0
    jne .bm
    mov qword [r13+48],0x00100000       ; 1 MiB MMIO BAR5
.bm:
    mov rax,[gpu_ecam]
    test rax,rax
    jz .next
    or word [rax+4],0x0006              ; PCI_CMD: MEM | BUS_MASTER
.next:
    add r12,64
    add r13,64
    dec ebx
    jmp .dev
.done:
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; Post-ExitBootServices Transport Primitives (consumed by shared B5-B8)
; All functions maintain rsp % 16 == 0 before every call.
; ============================================================================

; nv23_delay_us(edi = us) - ACPI PM timer (3.579545 MHz) with rdtsc fallback
nv23_delay_us:
    push rbx
    push r12
    mov eax,edi
    mov dx,[timer_port]
    test dx,dx
    jz .tsc
    imul r12,rax,4                      ; ~3.58 ticks/us -> safe upper bound
    in eax,dx
    and eax,0xffffff
    mov ebx,eax
.pm_lp:
    pause
    in eax,dx
    and eax,0xffffff
    sub eax,ebx
    and eax,0xffffff
    cmp rax,r12
    jb .pm_lp
    jmp .done
.tsc:
    imul r12,rax,4000                   ; conservative ~4 GHz fallback
    rdtsc
    shl rdx,32
    or rax,rdx
    mov rbx,rax
.tsc_lp:
    pause
    rdtsc
    shl rdx,32
    or rax,rdx
    sub rax,rbx
    cmp rax,r12
    jb .tsc_lp
.done:
    pop r12
    pop rbx
    ret

; ip_rd32(edi = slot, esi = seg, edx = reg_dw_off) -> eax = val, edx = 0 ok / 1 err
ip_rd32:
    push rbx
    mov ecx,edx
    mov edx,esi
    mov esi,edi
    lea rdi,[disc_info]
    call nv23_slot_reg_byte_off
    cmp eax,-1
    je .err
    mov rbx,[nv23_bar5]
    mov eax,[rbx+rax]
    xor edx,edx
    pop rbx
    ret
.err:
    xor eax,eax
    mov edx,1
    pop rbx
    ret

; ip_wr32(edi = slot, esi = seg, edx = reg_dw_off, ecx = val) -> eax = 1 ok / 0 err
ip_wr32:
    push rbx
    push r12
    sub rsp,8                           ; 2 pushes + 8 = 24 -> aligned
    mov r12d,ecx
    mov ecx,edx
    mov edx,esi
    mov esi,edi
    lea rdi,[disc_info]
    call nv23_slot_reg_byte_off
    cmp eax,-1
    je .err
    mov rbx,[nv23_bar5]
    mov [rbx+rax],r12d
    mov eax,1
    jmp .out
.err:
    xor eax,eax
.out:
    add rsp,8
    pop r12
    pop rbx
    ret

; ip_rmw32(edi = slot, esi = seg, edx = reg_dw_off, ecx = clr, r8d = set) -> eax = 1 ok / 0 err
ip_rmw32:
    push rbx
    push r12
    push r13                            ; 3 pushes = 24 -> aligned
    mov r12d,ecx
    mov r13d,r8d
    mov ecx,edx
    mov edx,esi
    mov esi,edi
    lea rdi,[disc_info]
    call nv23_slot_reg_byte_off
    cmp eax,-1
    je .err
    mov rbx,[nv23_bar5]
    mov edx,[rbx+rax]
    not r12d
    and edx,r12d
    or edx,r13d
    mov [rbx+rax],edx
    mov eax,1
    pop r13
    pop r12
    pop rbx
    ret
.err:
    xor eax,eax
    pop r13
    pop r12
    pop rbx
    ret

; bar0_wr32_buf(rdi = vram_byte_off, esi = dword_count, rdx = src_cpu*) -> eax = 1 ok
bar0_wr32_buf:
    push rsi
    push rdi
    mov ecx,esi
    mov rsi,rdx
    add rdi,[nv23_bar0]
    rep movsd
    sfence
    pop rdi
    pop rsi
    mov eax,1
    ret

; bar0_rd32_buf(rdi = vram_byte_off, esi = dword_count, rdx = dst_cpu*) -> eax = 1 ok
bar0_rd32_buf:
    push rsi
    push rdi
    mov ecx,esi
    mov rsi,rdi
    add rsi,[nv23_bar0]
    mov rdi,rdx
    rep movsd
    pop rdi
    pop rsi
    mov eax,1
    ret

; nv23_hdp_flush() - drain WC VRAM writes and invalidate HDP read cache
nv23_hdp_flush:
    push rbx
    sfence
    mov rax,[nv23_bar0]
    mov ebx,[rax+VRAM_GART_REL_OFF+0xffc]
    mov edi,NV23_SLOT_HDP
    xor esi,esi
    mov edx,regHDP_READ_CACHE_INVALIDATE
    mov ecx,1
    call ip_wr32
    mov edi,NV23_SLOT_HDP
    xor esi,esi
    mov edx,regHDP_READ_CACHE_INVALIDATE
    call ip_rd32
    pop rbx
    ret

; nv23_read_temp_c() -> eax = die temp C (updates [hud_temp_c])
nv23_read_temp_c:
    sub rsp,8                           ; 0 pushes + 8 -> aligned before call
    cmp byte [nv23_hw_ready],0
    je .cached
    mov edi,NV23_SLOT_THM
    xor esi,esi
    mov edx,THM_CG_MULT_THERMAL_STATUS_OFF
    call ip_rd32
    test edx,edx
    jnz .cached
    mov edi,eax
    call nv23_thm_decode_temp_c
    cmp eax,150
    ja .cached
    mov [hud_temp_c],eax
    add rsp,8
    ret
.cached:
    mov eax,[hud_temp_c]
    add rsp,8
    ret

; SMU v11.0.8 mailbox command (uses shared NV23_STALL_US ACPI PM timer)
smu_send_msg:
    push rbx
    push r12
    push r13                            ; 3 pushes -> aligned
    mov r12d,edi
    mov r13d,esi

    mov edi,NV23_SLOT_MP1
    xor esi,esi
    mov edx,MP1_C2PMSG_90_OFF
    xor ecx,ecx
    call ip_wr32
    test eax,eax
    jz .fail

    mov edi,NV23_SLOT_MP1
    xor esi,esi
    mov edx,MP1_C2PMSG_82_OFF
    mov ecx,r13d
    call ip_wr32
    test eax,eax
    jz .fail

    mov edi,NV23_SLOT_MP1
    xor esi,esi
    mov edx,MP1_C2PMSG_66_OFF
    mov ecx,r12d
    call ip_wr32
    test eax,eax
    jz .fail

    mov ebx,2000                        ; 2000 x 500 us = 1 s
.poll:
    mov edi,NV23_SLOT_MP1
    xor esi,esi
    mov edx,MP1_C2PMSG_90_OFF
    call ip_rd32
    test edx,edx
    jnz .fail
    test eax,eax
    jnz .got
    mov edi,500
    NV23_STALL_US
    dec ebx
    jnz .poll
    jmp .fail
.got:
    mov edi,eax
    call nv23_smu_resp_ok
    test eax,eax
    jz .fail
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

; Clean GPU teardown (reuses shared nv23_engines_teardown + NV23_TEARDOWN_COMMON)
nv23_os_teardown:
    push rbx
    mov ebx,1
    cmp byte [nv23_gfxoff_dis],0
    je .t_eng
    mov edi,PPSMC_MSG_ALLOW_GFXOFF
    xor esi,esi
    call smu_send_msg
    mov byte [nv23_gfxoff_dis],0
.t_eng:
    call nv23_engines_teardown
    NV23_TEARDOWN_COMMON                ; shared DESTROY_TMR + DESTROY_RINGS
    mov byte [nv23_hw_ready],0
    pop rbx
    ret

; ============================================================================
; Runtime Callbacks for nv23_dense_bm.bin (bm_env)
; ============================================================================
nv23_os_alloc:
    mov rax,[m2_vram_cur]
    test rax,rax
    jz .oom
    mov rcx,[m2_vram_limit]
    sub rcx,rax
    jb .oom
    cmp rdi,rcx
    ja .oom
    mov rdx,rdi
    add rdx,4095
    jc .oom
    and rdx,-4096
    jnz .sz
    mov edx,4096
.sz:
    cmp rdx,rcx
    ja .oom
    add rdx,rax
    mov [m2_vram_cur],rdx
    ret
.oom:
    xor eax,eax
    ret

nv23_os_dma_copy:
    push rbx
    push r12
    push r13
    push r14
    push r15                            ; 5 pushes -> aligned
    mov r12,rdi
    mov r13,rsi
    mov r14,rdx
    test r14,r14
    jz .ok
    call nv23_hdp_flush
    lea r15,[sdma0_ring]
.lp:
    test r14,r14
    jz .ok
    mov rbx,r14
    cmp rbx,NV23_SDMA_MAX_CHUNK
    jbe .ch
    mov ebx,NV23_SDMA_MAX_CHUNK
.ch:
    mov rdi,r15
    mov rsi,r13
    mov rdx,r12
    mov ecx,ebx
    call nv23_sdma_emit_copy_linear
    test eax,eax
    jnz .err

    mov rax,[nv23_sdma_seq]
    inc rax
    mov [nv23_sdma_seq],rax

    mov rdi,r15
    mov rsi,GART_VA_SDMA0_FENCE
    mov rdx,rax
    call nv23_sdma_emit_fence64
    test eax,eax
    jnz .err

    mov rdi,r15
    call nv23_sdma_commit_wptr
    mov rdx,[nv23_bar2]
    mov [rdx+NV23_DB_SDMA0_IDX*4],rax
    sfence

    mov rdi,[dma_cpu]
    add rdi,DMA_OFF_SDMA0_WB+0x80
    mov rsi,[nv23_sdma_seq]
    call nv23_os_wait_u64
    test eax,eax
    jz .err

    add r12,rbx
    add r13,rbx
    sub r14,rbx
    jmp .lp
.ok:
    mov eax,1
    jmp .out
.err:
    xor eax,eax
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

nv23_os_submit:
    push rbx
    push r12
    push r13                            ; 3 pushes -> aligned
    mov r12,rdi
    mov r13,rsi

    call nv23_hdp_flush

    lea rbx,[mec0_ring]
    mov rdi,rbx
    mov rsi,r12
    mov edx,r13d
    xor ecx,ecx
    call nv23_mec_ring_emit_ib
    test eax,eax
    jnz .err

    mov rax,[nv23_mec_seq]
    inc rax
    mov [nv23_mec_seq],rax

    mov rdi,rbx
    mov rsi,GART_VA_MEC_FENCE
    mov rdx,rax
    call nv23_mec_ring_emit_release_mem64
    test eax,eax
    jnz .err

    mov rdi,rbx
    call nv23_mec_commit_wptr
    mov rdx,[nv23_bar2]
    mov [rdx+NV23_DB_MEC_RING0_IDX*4],rax
    sfence

    mov rax,[nv23_mec_seq]
    jmp .out
.err:
    xor eax,eax
.out:
    pop r13
    pop r12
    pop rbx
    ret

nv23_os_wait_u64:
    push rbx
    push r12
    push r13
    push r14
    sub rsp,8                           ; 4 pushes + 8 = 40 -> aligned
    mov r12,rdi
    mov r13,rsi

    mov dx,[timer_port]
    xor ebx,ebx
    test dx,dx
    jz .no_pm0
    in eax,dx
    and eax,0xffffff
    mov ebx,eax
    mov ecx,eax
    sub ecx,[hud_idle_pm]
    and ecx,0xffffff
    add [hud_wait_tot],rcx
.no_pm0:

    call net_now_ms
    mov r14,rax
.poll:
    lfence
    cmp [r12],r13
    jae .done
    pause
    call net_now_ms
    sub rax,r14
    cmp rax,15000
    jb .poll

    xor eax,eax
    jmp .out

.done:
    mov dx,[timer_port]
    test dx,dx
    jz .no_pm1
    in eax,dx
    and eax,0xffffff
    mov [hud_idle_pm],eax
    sub eax,ebx
    and eax,0xffffff
    add [hud_wait_busy],rax
    add [hud_wait_tot],rax
.no_pm1:
    mov edi,NV23_SLOT_HDP
    xor esi,esi
    mov edx,regHDP_READ_CACHE_INVALIDATE
    mov ecx,1
    call ip_wr32
    mov edi,NV23_SLOT_HDP
    xor esi,esi
    mov edx,regHDP_READ_CACHE_INVALIDATE
    call ip_rd32
    mov eax,1
.out:
    add rsp,8
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ============================================================================
; gpu_probe - boot-time entry from loader.asm (and `gpu` shell command)
; ============================================================================
gpu_probe:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,8                           ; 6 pushes + 8 = 56 -> aligned

    cmp byte [nv23_hw_ready],0
    jne .launch

    mov byte [psp_ring_up],0
    mov byte [tmr_up],0
    mov byte [db_aper_up],0
    mov byte [sdma_up],0
    mov byte [mec_up],0
    mov byte [nv23_gfxoff_dis],0

    ; 1. Locate matched Navi 23 PCI record
    lea r12,[pci_list]
    lea r13,[bar_lengths]
    mov ebx,[pci_count]
.find:
    test ebx,ebx
    jz .no_gpu
    mov eax,[r12+4]
    call gpu_match_pci_id
    test rax,rax
    jnz .found
    add r12,64
    add r13,64
    dec ebx
    jmp .find

.found:
    mov ebp,[r12+4]
    mov [gpu_pci_id],ebp
    lea rcx,[gpu_pci_id_table]
    mov edx,[rax+GPU_PCI_NAME_OFF]
    add rdx,rcx
    mov [gpu_name_ptr],rdx
    mov edx,[rax+GPU_PCI_ARCH_OFF]
    add rdx,rcx
    mov [gpu_arch_ptr],rdx
    mov edx,[rax+GPU_PCI_TDP_OFF]
    add rdx,rcx
    mov [gpu_tdp_ptr],rdx

    ; Validate BAR0 (VRAM), BAR2 (Doorbell), BAR5 (MMIO) are all assigned
    mov rax,[r12+8]
    test rax,rax
    jz .fail_disc
    mov [nv23_bar0],rax
    mov rax,[r13+8]
    test rax,rax
    jz .fail_disc
    mov [nv23_bar0_len],rax
    mov rax,[r12+24]
    test rax,rax
    jz .fail_disc
    mov [nv23_bar2],rax
    mov rax,[r12+48]
    test rax,rax
    jz .fail_disc
    mov [nv23_bar5],rax
    mov [gpu_bar0],rax
    mov rax,[r12+8]
    mov [gpu_bar1],rax

    mov rax,[gpu_ecam]
    test rax,rax
    jz .no_ecam
    or word [rax+4],0x0006
.no_ecam:

    say k_nv23_probe_hdr
    ; 2. Read VRAM size (1 <= vram_mb <= 65536) & parse IP_DISCOVERY
    mov rbx,[nv23_bar5]
    mov eax,[rbx+mmRCC_CONFIG_MEMSIZE*4]
    test eax,eax
    jz .fail_disc
    cmp eax,65536
    ja .fail_disc
    mov [vram_mib],eax
    shl rax,20
    mov [vram_bytes],rax
    mov [m1_usable_fb],rax

    mov rdi,rax
    sub rdi,DISCOVERY_TMR_OFFSET
    jb .fail_disc
    cmp rdi,[nv23_bar0_len]
    jae .fail_disc
    add rdi,[nv23_bar0]
    mov esi,DISCOVERY_TMR_SIZE
    lea rdx,[disc_info]
    call nv23_parse_discovery
    test eax,eax
    jnz .fail_disc

    ; 3. Read & cross-check FB_LOCATION_BASE on GFXHUB and MMHUB
    mov edi,NV23_SLOT_GC
    mov esi,regGCMC_VM_FB_LOCATION_BASE_IDX
    mov edx,regGCMC_VM_FB_LOCATION_BASE
    call ip_rd32
    test edx,edx
    jnz .fail_disc
    and eax,0xffff
    mov r12d,eax

    mov edi,NV23_SLOT_MMHUB
    mov esi,regMMMC_VM_FB_LOCATION_BASE_IDX
    mov edx,regMMMC_VM_FB_LOCATION_BASE
    call ip_rd32
    test edx,edx
    jnz .fail_disc
    and eax,0xffff
    cmp eax,r12d
    jne .fail_disc

    mov eax,r12d
    shl rax,24
    mov rcx,0x1000000000
    cmp rax,rcx
    jb .fail_disc
    mov [fb_mc_base],rax
    add rax,[vram_bytes]
    dec rax
    mov [fb_mc_end],rax

    ; Map [fb_mc_base .. +bar0_len] -> [nv23_bar0 ..] as WC (CPU VA == GPU VA)
    mov rdi,[fb_mc_base]
    mov rsi,[nv23_bar0]
    mov r8,[nv23_bar0_len]
    shr r8,12
    mov r9d,WC_BITS
    call map_pages
    mov rax,cr3
    mov cr3,rax

    ; 4. Shared B5 (GFXHUB/MMHUB GPUVM + Context0 VRAM GART + HDP flush)
    call step_b5_gpuvm
    test eax,eax
    jz .fail_b5

    ; 5. Shared B6 (PSP v11.0.12 + 12 IP FWs + RLC autoload + ASD)
    call step_b6_psp_boot
    test eax,eax
    jz .fail_b6

    ; 6. Shared B7/B8 (NBIO doorbells + SDMA0 v5.2 + MEC HQD)
    call nv23_sdma0_bringup
    test eax,eax
    jz .fail_b7
    mov rax,[dma_cpu]
    mov qword [rax+DMA_OFF_SDMA0_WB+0x80],0

    call nv23_mec0_bringup
    test eax,eax
    jz .fail_b7
    mov [nv23_gc_base0],eax
    mov rax,[dma_cpu]
    mov qword [rax+DMA_OFF_MEC_WB+0x80],0
    mov qword [nv23_mec_seq],0
    mov qword [nv23_sdma_seq],0

    ; 7. SMU v11.0.8 handshake (TestMessage, GetSmuVersion, DisallowGfxOff)
    mov edi,PPSMC_MSG_TEST_MESSAGE
    mov esi,0x11111111
    call smu_send_msg
    test eax,eax
    jz .fail_b7
    cmp edx,0x11111112
    jne .fail_b7

    mov edi,PPSMC_MSG_GET_SMU_VERSION
    xor esi,esi
    call smu_send_msg
    test eax,eax
    jz .fail_b7
    mov [nv23_smu_ver],edx

    mov edi,PPSMC_MSG_DISALLOW_GFXOFF
    xor esi,esi
    call smu_send_msg
    test eax,eax
    jz .fail_b7
    mov byte [nv23_gfxoff_dis],1

    mov byte [nv23_hw_ready],1
    call nv23_read_temp_c

    mov rax,[fb_mc_base]
    add rax,0x04000000                  ; past GOP FB + GART (16M) + TMR (32M)
    mov [m2_vram_base],rax
    mov rax,[fb_mc_base]
    add rax,[vram_bytes]
    sub rax,0x00200000                  ; keep top 2 MiB (IP_DISCOVERY + BIOS)
    mov [m2_vram_limit],rax

    say k_nv23_hw_ok

.launch:
    cmp qword [q35_gguf_pa],0
    je .done

    ; Reset VRAM bump pointer on every launch so re-running `gpu` never leaks
    mov rax,[m2_vram_base]
    mov [m2_vram_cur],rax

    mov edi,0x400000
    mov ecx,(Q35_ARENA_PAGES * 4096) / 8
    xor eax,eax
    rep stosq

    mov edi,0x400000
    lea rsi,[q35_engine_bin]
    mov ecx,Q35_ENGINE_BIN_SIZE
    rep movsb
    sfence

    lea rdi,[q35_hud_metrics]
    xor eax,eax
    mov ecx,128 / 8
    rep stosq
    lea rdi,[llm_ops_table]
    mov ecx,LLM_OPS_TABLE_SIZE / 8
    rep stosq
    lea rdi,[llm_info_cur]
    mov ecx,128 / 8
    rep stosq

    lea rbx,[q35_env]
    mov rax,[q35_gguf_pa]
    mov [rbx+0],rax
    mov rax,[q35_gguf_size]
    mov [rbx+8],rax
    lea rax,[nv23_os_alloc]
    mov [rbx+16],rax
    lea rax,[nv23_os_dma_copy]
    mov [rbx+24],rax
    lea rax,[nv23_os_submit]
    mov [rbx+32],rax
    lea rax,[nv23_os_wait_u64]
    mov [rbx+40],rax
    mov rax,[dma_cpu]
    add rax,DMA_OFF_MEC_WB+0x80
    mov [rbx+48],rax
    lea rax,[emit]
    mov [rbx+56],rax
    lea rax,[emit_serial_only]
    mov [rbx+64],rax
    lea rax,[ui_enter_chat_hdr]
    mov [rbx+72],rax
    lea rax,[read_line_dual]
    mov [rbx+80],rax
    lea rax,[ui_set_fg]
    mov [rbx+88],rax
    lea rax,[reboot]
    mov [rbx+96],rax
    lea rax,[poweroff]
    mov [rbx+104],rax
    movzx eax,word [timer_port]
    mov [rbx+112],rax
    lea rax,[tui_draw_chrome]
    mov [rbx+120],rax
    lea rax,[tui_clear_chat]
    mov [rbx+128],rax
    lea rax,[tui_hud_refresh]
    mov [rbx+136],rax
    lea rax,[q35_hud_metrics]
    mov [rbx+144],rax
    mov rax,[m2_vram_limit]
    sub rax,[m2_vram_cur]
    mov [rbx+152],rax
    lea rax,[net_poll]
    mov [rbx+160],rax
    lea rax,[http_register_engine]
    mov [rbx+168],rax
    lea rax,[net_print_status]
    mov [rbx+176],rax
    lea rax,[net_poll_rx_only]
    mov [rbx+184],rax
    lea rax,[net_arp_announce]
    mov [rbx+192],rax
    lea rax,[net_stack_init]
    mov [rbx+200],rax
    lea rax,[llm_ops_table]
    mov [rbx+208],rax
    lea rax,[os_main_run]
    mov [rbx+216],rax
    mov rax,[nv23_heap_pa]
    mov [rbx+224],rax
    mov rax,NV23_OS_HEAP_BYTES
    mov [rbx+232],rax
    mov eax,[nv23_gc_base0]
    mov [rbx+240],rax

    mov rdi,rbx
    mov eax,0x400000
    call rax

    mov qword [http_gen_fn],0
    mov byte [tui_active],0
    mov byte [font_scale],0
    mov dword [scroll_top],0
    mov dword [background],0x000a0f18
    mov dword [foreground],0x00ffffff
    jmp .done

.no_gpu:
    say k_nv23_no_gpu
    jmp .done
.fail_disc:
    say k_nv23_fail_disc
    jmp .done
.fail_b5:
    say k_nv23_fail_b5
    jmp .teardown
.fail_b6:
    say k_nv23_fail_b6
    jmp .teardown
.fail_b7:
    say k_nv23_fail_b7
.teardown:
    call nv23_os_teardown
.done:
    add rsp,8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
