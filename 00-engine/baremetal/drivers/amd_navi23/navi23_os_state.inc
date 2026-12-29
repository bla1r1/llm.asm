; ============================================================================
; drivers/amd_navi23/navi23_os_state.inc - BSS state for Navi 23 OS driver
; Reuses shared B5-B6 BSS via NV23_B0_B6_BSS.
; ============================================================================

NV23_B0_B6_BSS

reserve_align 16
nv23_heap_pa:       resq 1
nv23_bar0:          resq 1
nv23_bar0_len:      resq 1
nv23_bar2:          resq 1
nv23_bar5:          resq 1
nv23_mec_seq:       resq 1
nv23_sdma_seq:      resq 1
q35_gguf_pages:     resq 1
nv23_gc_base0:      resd 1
nv23_smu_ver:       resd 1
nv23_hw_ready:      resb 1
db_aper_up:         resb 1
sdma_up:            resb 1
mec_up:             resb 1
nv23_gfxoff_dis:    resb 1
resb 3
reserve_align 16
mqd_params:         resb MQDP_STRUCT_SIZE
sdma0_ring:         resb SDMA_RING_STRUCT_SIZE
mec0_ring:          resb MEC_RING_STRUCT_SIZE
