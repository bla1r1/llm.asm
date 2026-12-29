"""Native host unit tests for AMD Navi 23 M4 pure-NASM SMU & HAL modules.

Usage: test_nv23_m4.py build/libnv23_m4_test.so

Exercises every SysV x86-64 function in:
  - drivers/amd_navi23/navi23_smu.inc (THM temp decode, SMU clk arg encode, resp check)
  - drivers/amd_navi23/navi23_hal.inc (overflow-safe VRAM & coherent GART bump
    allocators, VA->CPU translation, GFX10.3 RSRC1/RSRC2 encoders, 44-dword
    fill_launch + patch_launch)
"""
import ctypes
import struct
import sys

NV23_LAUNCH_DW = 44
NV23_LAUNCH_THREADS_X = 32
NV23_LAUNCH_GRID_X = 40
NV23_ALLOC_VRAM = 0
NV23_ALLOC_COHERENT = 2


def load_lib(path):
    lib = ctypes.CDLL(path)
    lib.nv23_thm_decode_temp_c.argtypes = [ctypes.c_uint32]
    lib.nv23_thm_decode_temp_c.restype = ctypes.c_uint32
    lib.nv23_smu_encode_clk_arg.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
    lib.nv23_smu_encode_clk_arg.restype = ctypes.c_uint32
    lib.nv23_smu_resp_ok.argtypes = [ctypes.c_uint32]
    lib.nv23_smu_resp_ok.restype = ctypes.c_uint32

    lib.nv23_hal_ctx_init.argtypes = [
        ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
    ]
    lib.nv23_hal_ctx_init.restype = ctypes.c_uint32
    lib.nv23_hal_alloc_ctx.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32]
    lib.nv23_hal_alloc_ctx.restype = ctypes.c_uint64
    lib.nv23_hal_sys_va_to_cpu.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
    lib.nv23_hal_sys_va_to_cpu.restype = ctypes.c_uint64
    lib.nv23_hal_encode_rsrc1.argtypes = [ctypes.c_uint32]
    lib.nv23_hal_encode_rsrc1.restype = ctypes.c_uint32
    lib.nv23_hal_encode_rsrc2.argtypes = [ctypes.c_uint32]
    lib.nv23_hal_encode_rsrc2.restype = ctypes.c_uint32
    lib.nv23_hal_fill_launch_ctx.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint32, ctypes.c_uint32,
    ]
    lib.nv23_hal_fill_launch_ctx.restype = ctypes.c_int32
    lib.nv23_hal_patch_launch.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32]
    return lib


def test_smu_and_thm(lib):
    # THM CG_MULT_THERMAL_STATUS: CTF_TEMP at bits [17:9]
    assert lib.nv23_thm_decode_temp_c(0) == 0
    assert lib.nv23_thm_decode_temp_c((48 << 9) | 0xfffc01ff) == 48
    assert lib.nv23_thm_decode_temp_c(110 << 9) == 110
    assert lib.nv23_thm_decode_temp_c(0xFFFFFFFF) == 511

    # SMU clk arg encoding: (clk_id << 16) | freq_mhz
    assert lib.nv23_smu_encode_clk_arg(0, 2490) == 0x000009BA
    assert lib.nv23_smu_encode_clk_arg(2, 875) == 0x0002036B

    # PPSMC response check
    assert lib.nv23_smu_resp_ok(1) == 1
    for bad in (0, 0xFC, 0xFD, 0xFE, 0xFF, 2):
        assert lib.nv23_smu_resp_ok(bad) == 0


def test_hal_allocators(lib):
    ctx = (ctypes.c_uint8 * 128)()
    # Allocate page-aligned host backing pool for coherent sysmem tests
    raw_sys = (ctypes.c_uint8 * (4096 * 6))()
    sys_base_addr = (ctypes.addressof(raw_sys) + 4095) & ~4095
    # Fill with non-zero poison to verify alloc zero-fills coherent sysmem
    ctypes.memset(sys_base_addr, 0xAA, 4096 * 4)

    vram_base = 0x00000080_04000000
    vram_bytes = 4096  # 16 x 256B chunks
    sys_va_base = 0x00180000
    sys_bytes = 4096 * 4

    # Reject misaligned / zero / wrapping init arguments
    assert lib.nv23_hal_ctx_init(ctx, vram_base + 128, vram_bytes, sys_va_base, sys_base_addr, sys_bytes) == 0
    assert lib.nv23_hal_ctx_init(ctx, vram_base, 0, sys_va_base, sys_base_addr, sys_bytes) == 0
    assert lib.nv23_hal_ctx_init(ctx, 0xFFFFFFFFFFFFF000, 0x2000, sys_va_base, sys_base_addr, sys_bytes) == 0
    assert lib.nv23_hal_ctx_init(ctx, vram_base, vram_bytes, sys_va_base + 256, sys_base_addr, sys_bytes) == 0

    # Valid init
    assert lib.nv23_hal_ctx_init(ctx, vram_base, vram_bytes, sys_va_base, sys_base_addr, sys_bytes) == 1

    # VRAM allocations: 256 B aligned, zero -> 256 B, overflow wraparound rejected!
    a0 = lib.nv23_hal_alloc_ctx(ctx, 1, NV23_ALLOC_VRAM)
    a1 = lib.nv23_hal_alloc_ctx(ctx, 0, NV23_ALLOC_VRAM)
    a2 = lib.nv23_hal_alloc_ctx(ctx, 512, NV23_ALLOC_VRAM)
    assert a0 == vram_base
    assert a1 == vram_base + 256
    assert a2 == vram_base + 512
    assert lib.nv23_hal_alloc_ctx(ctx, 0xFFFFFFFFFFFFFFFF, NV23_ALLOC_VRAM) == 0
    assert lib.nv23_hal_alloc_ctx(ctx, 0xFFFFFFFFFFFFFF00, NV23_ALLOC_VRAM) == 0
    assert lib.nv23_hal_alloc_ctx(ctx, 4096, NV23_ALLOC_VRAM) == 0  # only 3072 left

    # Coherent GART sysmem allocations: 4 KiB aligned, zero-filled, VA->CPU works
    s0 = lib.nv23_hal_alloc_ctx(ctx, 100, NV23_ALLOC_COHERENT)
    s1 = lib.nv23_hal_alloc_ctx(ctx, 8192, NV23_ALLOC_COHERENT)
    assert s0 == sys_va_base
    assert s1 == sys_va_base + 4096
    c0 = lib.nv23_hal_sys_va_to_cpu(ctx, s0)
    c1 = lib.nv23_hal_sys_va_to_cpu(ctx, s1)
    assert c0 == sys_base_addr
    assert c1 == sys_base_addr + 4096
    # Verify zero-filled
    assert ctypes.string_at(c0, 4096) == b"\x00" * 4096
    assert ctypes.string_at(c1, 8192) == b"\x00" * 8192
    # Out-of-range VA->CPU and overflow sysmem alloc rejected
    assert lib.nv23_hal_sys_va_to_cpu(ctx, sys_va_base - 4096) == 0
    assert lib.nv23_hal_sys_va_to_cpu(ctx, sys_va_base + sys_bytes) == 0
    assert lib.nv23_hal_alloc_ctx(ctx, 0xFFFFFFFFFFFFFFFF, NV23_ALLOC_COHERENT) == 0
    assert lib.nv23_hal_alloc_ctx(ctx, 8192, NV23_ALLOC_COHERENT) == 0  # only 4096 left


def test_rsrc_and_fill_launch(lib):
    # Raw AMD_KD RSRC1 passthrough (bit 31 set)
    assert lib.nv23_hal_encode_rsrc1(0xE0AC000B) == 0xE0AC000B
    # VGPR count encoding (Wave32: 8-VGPR granularity)
    assert lib.nv23_hal_encode_rsrc1(3) == 0xE0AC0000
    assert lib.nv23_hal_encode_rsrc1(16) == 0xE0AC0001
    assert lib.nv23_hal_encode_rsrc1(28) == 0xE0AC0003
    assert lib.nv23_hal_encode_rsrc1(96) == 0xE0AC000B

    # RSRC2 LDS encoding (512-byte granules at bit 15 + RSRC2_KARG_TGIDX=0x84)
    assert lib.nv23_hal_encode_rsrc2(0) == 0x00000084
    assert lib.nv23_hal_encode_rsrc2(32) == 0x00008084
    assert lib.nv23_hal_encode_rsrc2(64) == 0x00008084
    assert lib.nv23_hal_encode_rsrc2(512) == 0x00008084
    assert lib.nv23_hal_encode_rsrc2(513) == 0x00010084

    # fill_launch + patch_launch
    ib = (ctypes.c_uint32 * 64)()
    code_va = 0x00000080_04000000
    karg_va = 0x00000000_00182000
    assert lib.nv23_hal_fill_launch_ctx(None, ib, code_va + 128, karg_va, 16, 32) == -1
    dw = lib.nv23_hal_fill_launch_ctx(None, ib, code_va, karg_va, 16, 32)
    assert dw == NV23_LAUNCH_DW
    assert ib[NV23_LAUNCH_THREADS_X] == 256
    assert ib[NV23_LAUNCH_GRID_X] == 1
    # Check RSRC1/RSRC2 inside IB: ACQUIRE_MEM(8) + PGM_LO(4) + RSRC1_PKT_HDR(2) -> idx 14, 15
    assert ib[14] == 0xE0AC0001
    assert ib[15] == 0x00008084
    # Patch grid_x=16, threads_x=128
    lib.nv23_hal_patch_launch(ib, 16, 128)
    assert ib[NV23_LAUNCH_GRID_X] == 16
    assert ib[NV23_LAUNCH_THREADS_X] == 128


def main():
    if len(sys.argv) < 2:
        print("usage: test_nv23_m4.py LIB", file=sys.stderr)
        sys.exit(2)
    lib = load_lib(sys.argv[1])
    for name, fn in [
        ("smu_v11_0_8_and_thm", test_smu_and_thm),
        ("hal_overflow_safe_allocators", test_hal_allocators),
        ("hal_rsrc_and_fill_launch", test_rsrc_and_fill_launch),
    ]:
        fn(lib)
        print(f"PASS {name}")
    print("PASS: all Navi 23 M4 native unit tests passed")


if __name__ == "__main__":
    main()
