"""Static binary audit for build/nv23-m4/BOOTX64.EFI.

Usage: nv23_m4_audit.py EFI

Re-assembles drivers/amd_navi23/navi23_m4.asm with a NASM symbol map (verifying
byte-identity against the built EFI image), disassembles .text with both
objdump and ndisasm, and enforces the M4 hardware safety contract:
  - zero port I/O (in/out/ins/outs) and zero privileged instructions;
  - exactly two controlled indirect transfers in .text:
      1) call rax inside efi_call (strictly UEFI allow-listed slots),
      2) jmp r11 inside hal_call (strictly the 8 hal/gpu_ops.inc slots);
  - all 8 hal/gpu_ops.inc vtable slots (0..56) exercised via hal_call;
  - zero ExitBootServices, zero ResetSystem, zero SetWatchdogTimer;
  - PciIo Mem.Write appears ONLY inside bar5_wr32, bar2_wr64, and bar0_wr32_buf;
  - PciIo Attributes appears ONLY inside step_b4_dma_bm and step_b9_teardown;
  - all 4 real in-tree RDNA2 smoke-test kernels (rmsnorm, gemv_q8, swiglu,
    argmax) reside in .data (past data_page) and end with RDNA2 S_ENDPGM;
  - zero test-seam artifacts (NV23 M4 SIM banner, QEMU edu 1234:11e8 ID);
  - zero BlockIO / DiskIO / GlobalVariable GUIDs.
"""
import hashlib
import re
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

BASE = 0x180000000
FORBIDDEN_GUIDS = {
    "EFI_BLOCK_IO_PROTOCOL": bytes.fromhex("215b4e965964d2118e3900a0c969723b"),
    "EFI_DISK_IO_PROTOCOL": bytes.fromhex("89f334ce14bad2118e3900a0c969723b"),
    "EFI_GLOBAL_VARIABLE": bytes.fromhex("61df4e8bfa95d211938a00a0c969723b"),
}
ALLOWED_SLOTS = {
    "BootServices": {72, 80, 88, 96, 112, 152, 248, 312},
    "PciIo": {16, 24, 48, 72, 80, 88, 96, 112, 120, 128},
    "ConOut": {8, 48},
    "ConIn": {8},
    "SFS": {8},
    "File": {8, 16, 32, 64},
}
ALL_HAL_SLOTS = {0, 8, 16, 24, 32, 40, 48, 56}


def disasm(path):
    ov = subprocess.run(["objdump", "--version"], capture_output=True, text=True).stdout
    llvm = "LLVM" in ov or "Apple" in ov
    intel = ["--x86-asm-syntax=intel"] if llvm else ["-M", "intel"]
    dis = subprocess.run(["objdump", "-d", *intel, str(path)], capture_output=True, text=True).stdout
    out = []
    for line in dis.splitlines():
        m = re.match(r"\s*([0-9a-f]+):\s+(?:[0-9a-f]{2} )+\s*\t?(.*)$", line)
        if m:
            t = re.sub(r"\s+", " ", m[2].strip())
            if not llvm:
                t = re.sub(r"\b(BYTE|WORD|DWORD|QWORD|XMMWORD|YMMWORD) PTR\b", lambda k: k[0].lower(), t)
                t = re.sub(r",(?=\S)", ", ", t)
                t = re.sub(r"([+-])(?=0x)", r" \1 ", t)
                t = re.sub(r"\s*<[^>]+>$", "", t)
                t = re.sub(r"^(call|jmp|je|jne|ja|jb|jae|jbe|jg|jl|jge|jle|js|jns) ([0-9a-f]{6,})$", r"\1 0x\2", t)
            out.append((int(m[1], 16), t))
    return out


def make_func_of(addr, end_addr):
    funcs = sorted((v, k) for k, v in addr.items() if "." not in k and addr["efi_call"] <= v < end_addr)

    def func_of(a):
        best = None
        for v, k in funcs:
            if v <= a:
                best = k
            else:
                break
        return best

    return func_of


def main():
    if len(sys.argv) < 2:
        print("usage: nv23_m4_audit.py EFI", file=sys.stderr)
        sys.exit(2)
    efi = Path(sys.argv[1]).resolve()
    root = Path(__file__).resolve().parent.parent
    img = efi.read_bytes()
    print(f"sha256 {hashlib.sha256(img).hexdigest()}  {efi} ({len(img)} bytes)")
    fails = []

    def check(ok, msg):
        print(("PASS " if ok else "FAIL ") + msg)
        if not ok:
            fails.append(msg)

    reloc_flags = []
    nr = subprocess.run(["nasm", "-hw"], capture_output=True, text=True)
    nh = nr.stdout if nr.returncode == 0 else subprocess.run(
        ["nasm", "-h"], capture_output=True, text=True).stdout
    for line in nh.splitlines():
        parts = line.split()
        if parts and parts[0] in ("reloc-abs-dword", "reloc-abs-qword"):
            reloc_flags.append(f"-w-{parts[0]}")

    with tempfile.TemporaryDirectory() as tmp:
        out, mapf = Path(tmp) / "nv23_m4.efi", Path(tmp) / "nv23_m4.map"
        r = subprocess.run(
            ["nasm", "-Wall", "-Werror", "-w-unknown-warning", *reloc_flags, f"-DNV23_MAP={mapf}", "-f", "bin",
             "drivers/amd_navi23/navi23_m4.asm", "-o", str(out)],
            cwd=root, capture_output=True, text=True
        )
        check(r.returncode == 0 and out.read_bytes() == img,
              "image re-assembles byte-identical from source (no test seams)")
        if r.returncode != 0:
            print(r.stderr)
            sys.exit(1)
        addr = {}
        for line in mapf.read_text().split("-- Symbols")[1].splitlines():
            m = re.fullmatch(r"\s*([0-9A-F]+)\s+([0-9A-F]+)\s+(\S+)", line)
            if m:
                addr[m[3]] = BASE + int(m[1], 16)

    code_end = min(addr[k] for k in ("gpu_pci_id_table", "pci_io_guid") if k in addr)
    func_of = make_func_of(addr, code_end)

    ins = disasm(efi)
    reach = [(a, t) for a, t in ins if addr["efi_call"] <= a < code_end]
    check(len(reach) > 1500, f"disassembled {len(reach)} reachable instructions")

    pio = re.compile(r"^(in|out|insb|insw|insd|outsb|outsw|outsd)\b")
    priv = re.compile(
        r"^(cli|sti|hlt|wrmsr|rdmsr|int|int3|into|lgdt|lidt|lldt|ltr|invlpg|wbinvd|invd|clts|sysret|iretq?|swapgs|"
        r"xsetbv|rdpmc|wrfsbase|wrgsbase)\b|^mov (cr|dr)[0-9]"
    )
    check(not [(hex(a), t) for a, t in reach if pio.match(t)], "no port I/O instructions (objdump)")
    check(not [(hex(a), t) for a, t in reach if priv.match(t)], "no privileged instructions (objdump)")

    code_bytes = img[addr["efi_call"] - BASE:code_end - BASE]
    nd = subprocess.run(["ndisasm", "-b", "64", "-o", hex(addr["efi_call"]), "-"],
                        input=code_bytes, capture_output=True).stdout.decode()
    nd_ins = [re.sub(r"\s+", " ", l.split(None, 2)[2]) for l in nd.splitlines() if len(l.split(None, 2)) == 3]
    check(not [t for t in nd_ins if pio.match(t)], f"no port I/O instructions (ndisasm, {len(nd_ins)} instructions)")

    ind_calls = [(a, func_of(a), t) for a, t in reach if re.match(r"^(call|jmp) (r\w+|qword ptr)", t)]
    ind_ok = (
        len(ind_calls) == 2
        and ind_calls[0][1] == "efi_call" and ind_calls[0][2] == "call rax"
        and ind_calls[1][1] == "hal_call" and ind_calls[1][2] == "jmp r11"
    )
    check(ind_ok, f"exactly 2 controlled indirect transfers (efi_call + hal_call): {[(hex(a), fn, t) for a, fn, t in ind_calls]}")

    glob = {addr[k]: n for k, n in [
        ("bs", "BootServices"), ("pci_io", "PciIo"), ("con_out", "ConOut"),
        ("con_in", "ConIn"), ("sfs_proto", "SFS"), ("esp_root", "File"), ("cur_file", "File")
    ] if k in addr}
    hal_base = addr["gpu_ops_table"]
    regsrc, sites, hal_sites = {}, [], []
    for a, t in reach:
        m = re.match(r"mov (rdi|rax|r11), qword ptr \[rip \+ 0x[0-9a-f]+\] # 0x([0-9a-f]+)", t)
        if m:
            target = int(m[2], 16)
            if hal_base <= target < hal_base + 64 and (target - hal_base) % 8 == 0:
                regsrc[m[1]] = f"HAL+{target - hal_base}"
            else:
                regsrc[m[1]] = glob.get(target, "?" + m[2])
            continue
        m = re.match(r"mov rax, qword ptr \[(rdi|rax) \+ 0x([0-9a-f]+)\]", t)
        if m:
            regsrc["rax"] = f"{regsrc.get(m[1], '?')}+{int(m[2], 16)}"
            continue
        if re.match(rf"(call|jmp) 0x{addr['efi_call']:x}\b", t):
            sites.append((a, func_of(a), regsrc.get("rax", "?")))
        elif re.match(rf"(call|jmp) 0x{addr['hal_call']:x}\b", t):
            hal_sites.append((a, func_of(a), regsrc.get("r11", "?")))

    counts = Counter(s[2] for s in sites)
    bad_sites = [(hex(a), fn, s) for a, fn, s in sites
                 if "+" not in s or s.split("+")[0] not in ALLOWED_SLOTS
                 or int(s.split("+")[1]) not in ALLOWED_SLOTS[s.split("+")[0]]]
    check(len(sites) >= 24 and not bad_sites,
          f"all efi_call sites within allow-list: {dict(sorted(counts.items()))} bad={bad_sites}")

    hal_slots_seen = set()
    bad_hal = []
    for a, fn, s in hal_sites:
        if s.startswith("HAL+") and int(s.split("+")[1]) in ALL_HAL_SLOTS:
            hal_slots_seen.add(int(s.split("+")[1]))
        else:
            bad_hal.append((hex(a), fn, s))
    check(not bad_hal and hal_slots_seen == ALL_HAL_SLOTS,
          f"all 8 hal/gpu_ops.inc slots exercised via hal_call: seen={sorted(hal_slots_seen)} bad={bad_hal}")

    mem_writes = sorted(fn for a, fn, s in sites if s == "PciIo+24")
    check(mem_writes == ["bar0_wr32_buf", "bar2_wr64", "bar5_wr32"],
          f"PciIo Mem.Write confined to bar5_wr32, bar2_wr64, and bar0_wr32_buf: {mem_writes}")

    attr_calls = sorted({fn for a, fn, s in sites if s == "PciIo+120"})
    check(attr_calls == ["step_b4_dma_bm", "step_b9_teardown"],
          f"PciIo Attributes confined to B4 enable + B9 disable: {attr_calls}")

    for ksym, kend in [
        ("amd_rmsnorm_code", "amd_rmsnorm_code_end"),
        ("amd_gemv_q8_code", "amd_gemv_q8_code_end"),
        ("amd_swiglu_code", "amd_swiglu_code_end"),
        ("amd_argmax_code", "amd_argmax_code_end"),
    ]:
        in_data = ksym in addr and kend in addr and addr["data_page"] < addr[ksym] < addr[kend] <= addr["data_end"]
        kbytes = img[addr[ksym] - BASE:addr[kend] - BASE] if in_data else b""
        has_endpgm = len(kbytes) >= 4 and kbytes[-4:] == b"\x00\x00\x81\xbf"
        check(in_data and has_endpgm, f"{ksym} in .data ({len(kbytes)} B) ending with RDNA2 S_ENDPGM")

    check(b"NV23 M4 SIM" not in img, "NV23 M4 SIM banner absent from hardware image")
    check(b"\x34\x12\xe8\x11" not in img, "QEMU edu PCI ID (1234:11e8) absent from hardware image")
    for name, guid in FORBIDDEN_GUIDS.items():
        check(guid not in img, f"{name} absent")

    print(f"{'PASS' if not fails else 'FAIL'}: nv23 M4 binary audit, {len(fails)} failures")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
