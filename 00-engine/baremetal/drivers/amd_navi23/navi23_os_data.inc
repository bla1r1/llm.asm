; ============================================================================
; drivers/amd_navi23/navi23_os_data.inc - Read-only data for Navi 23 OS driver
; Reuses shared vmhub_gc_regs/vmhub_mm_regs & B5-B6 strings via NV23_B0_B6_RODATA.
; ============================================================================

NV23_B0_B6_RODATA

align 2, db 0
k_nv23_p_sos:      dw __utf16__('\NV23\SOS.BIN'), 0
k_nv23_p_ta:       dw __utf16__('\NV23\TA.BIN'), 0
k_nv23_p_smc:      dw __utf16__('\NV23\SMC.BIN'), 0
k_nv23_p_rlc:      dw __utf16__('\NV23\RLC.BIN'), 0
k_nv23_p_mec:      dw __utf16__('\NV23\MEC.BIN'), 0
k_nv23_p_sdma:     dw __utf16__('\NV23\SDMA.BIN'), 0
k_nv23_model_path: dw __utf16__('\MODEL.GGUF'), 0

k_nv23_gg_name:    db 'general.name',0
k_nv23_fw_ok:      db `NV23: loaded & parsed 6 signed dimgrey_cavefish firmware blobs\r\n`,0
k_nv23_load_esp:   db `Loading \MODEL.GGUF from ESP: `,0
k_nv23_probe_hdr:  db `NV23: probing AMD Radeon RX 6600 (Navi 23 / gfx1032)...\r\n`,0
k_nv23_hw_ok:      db `NV23: RX 6600 silicon ready! Starting RDNA2 dense engine...\r\n`,0
k_nv23_no_gpu:     db `NV23: no Navi 23 GPU found\r\n`,0
k_nv23_fail_disc:  db `NV23: BAR / IP_DISCOVERY / FB_LOCATION failed\r\n`,0
k_nv23_fail_b5:    db `NV23: B5 GPUVM failed\r\n`,0
k_nv23_fail_b6:    db `NV23: B6 PSP boot failed\r\n`,0
k_nv23_fail_b7:    db `NV23: B7/B8 SDMA/MEC/SMU failed\r\n`,0
