"""QEMU/OVMF simulation test suite for AMD Navi 23 bare-metal M2 (zero GPU needed).

Usage: nv23_m2_sim_suite.py [--jobs N] [--only NAME ...]

Exercises full M2 bring-up under QEMU/OVMF with the QEMU edu PCI device
(1234:11e8) backing navi23_m2_sim.inc:
  - nogpu-iso:     hardware image with no Navi 23 -> clean X0 exit
  - m2-pass:       cold boot (BL loads KDB->SPL->SysDrv->SOS, KM ring, TOC, TMR
                   6 MiB, ASD, 13 IP FWs, AUTOLOAD_RLC, teardown) -> PASS
  - m2-iommu:      same full M2 boot behind intel-iommu (VT-d) -> PASS
  - m2-sos-alive:  SOS already alive at boot (C2PMSG_81 != 0) -> PASS
  - m2-fault-2..9: TLB timeout, BL stuck, SOS dead, ring create err, LOAD_TOC err,
                   SETUP_TMR err, LOAD_IP_FW reject, AUTOLOAD_RLC timeout ->
                   each reports exact step/reason AND runs B7 teardown cleanly!
"""
import concurrent.futures
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOG_DIR = ROOT / "build" / "qemu-nv23-m2"

SIM = "-DNV23_SIM -DNV23_HOLD_S=0"

PASS_CORE = [
    "B0 ok: Navi 23 PCI and BAR0/BAR5 ready.",
    "VRAM 8192 MiB",
    "B2 ok: IP_DISCOVERY parsed.",
    "parsed SMC=1 RLC items=9 MEC=2 SDMA=2",
    "B3 ok: SOS/TA/SMC/RLC/MEC/SDMA containers valid.",
    "B4 ok: DMA arena mapped, Bus Master enabled.",
    "GPUVM 4-level walk verified (2M VRAM + 4K sysmem), pages=5",
    "B5 ok: GFXHUB + MMHUB programmed and TLBs flushed.",
    "PSP KM ring created at GART 0x0",
    "PSP TMR setup ok, size=6291456 B",
    "PSP LOAD_IP_FW complete, count=12",
    "PSP ASD loaded",
    "B6 ok: PSP AUTOLOAD_RLC and ASD complete.",
    "B7 teardown complete: PSP ring stopped, Bus Master off, DMA freed.",
    "NV23 M2 PASS: PSP v11.0.12 + signed FW + GFXHUB/MMHUB GPUVM verified",
    "Exit X0: Returning EFI_SUCCESS.",
]

CASES = [
    ("nogpu-iso", "", "", "boot.iso", ["--key"],
     ["No Navi 23 GPU found.", "Exit X0: Returning EFI_SUCCESS."],
     ["NV23 M2 SIM", "NV23 M2 PASS", "NV23 M2 FAIL"]),
    ("m2-pass", "-sim", SIM, "boot.iso", ["--edu"],
     PASS_CORE + ["PSP BL loaded KDB/SPL/SysDrv/SOS (C2PMSG_81 alive)"], ["NV23 M2 FAIL"]),
    ("m2-iommu", "-sim", SIM, "boot.iso", ["--edu", "--iommu"],
     PASS_CORE + ["PSP BL loaded KDB/SPL/SysDrv/SOS (C2PMSG_81 alive)"], ["NV23 M2 FAIL"]),
    ("m2-sos-alive", "-sim-f1", f"{SIM} -DNV23_M2_FAULT=1", "boot.iso", ["--edu"],
     PASS_CORE + ["PSP SOS already alive (C2PMSG_81 nonzero)"],
     ["NV23 M2 FAIL", "PSP BL loaded"]),
    ("m2-fault-2", "-sim-f2", f"{SIM} -DNV23_M2_FAULT=2", "boot.iso", ["--edu"],
     ["NV23 M2 FAIL step=B5 reason=tlb_timeout", "B7 teardown complete", "Exit X0: Returning EFI_SUCCESS."],
     ["B5 ok", "NV23 M2 PASS"]),
    ("m2-fault-3", "-sim-f3", f"{SIM} -DNV23_M2_FAULT=3", "boot.iso", ["--edu"],
     ["NV23 M2 FAIL step=B6 reason=psp_bl", "B7 teardown complete", "Exit X0: Returning EFI_SUCCESS."],
     ["B6 ok", "NV23 M2 PASS"]),
    ("m2-fault-4", "-sim-f4", f"{SIM} -DNV23_M2_FAULT=4", "boot.iso", ["--edu"],
     ["NV23 M2 FAIL step=B6 reason=psp_sos", "B7 teardown complete", "Exit X0: Returning EFI_SUCCESS."],
     ["B6 ok", "NV23 M2 PASS"]),
    ("m2-fault-5", "-sim-f5", f"{SIM} -DNV23_M2_FAULT=5", "boot.iso", ["--edu"],
     ["NV23 M2 FAIL step=B6 reason=psp_ring", "B7 teardown complete", "Exit X0: Returning EFI_SUCCESS."],
     ["B6 ok", "NV23 M2 PASS"]),
    ("m2-fault-6", "-sim-f6", f"{SIM} -DNV23_M2_FAULT=6", "boot.iso", ["--edu"],
     ["NV23 M2 FAIL step=B6 reason=psp_toc", "B7 teardown complete", "Exit X0: Returning EFI_SUCCESS."],
     ["B6 ok", "NV23 M2 PASS"]),
    ("m2-fault-7", "-sim-f7", f"{SIM} -DNV23_M2_FAULT=7", "boot.iso", ["--edu"],
     ["NV23 M2 FAIL step=B6 reason=psp_tmr", "B7 teardown complete", "Exit X0: Returning EFI_SUCCESS."],
     ["B6 ok", "NV23 M2 PASS"]),
    ("m2-fault-8", "-sim-f8", f"{SIM} -DNV23_M2_FAULT=8", "boot.iso", ["--edu"],
     ["NV23 M2 FAIL step=B6 reason=psp_ipfw", "B7 teardown complete", "Exit X0: Returning EFI_SUCCESS."],
     ["B6 ok", "NV23 M2 PASS"]),
    ("m2-fault-9", "-sim-f9", f"{SIM} -DNV23_M2_FAULT=9", "boot.iso", ["--edu"],
     ["NV23 M2 FAIL step=B6 reason=psp_autoload", "B7 teardown complete", "Exit X0: Returning EFI_SUCCESS."],
     ["B6 ok", "NV23 M2 PASS"]),
    ("m2-fault-10", "-sim-f10", f"{SIM} -DNV23_M2_FAULT=10", "boot.iso", ["--edu"],
     ["NV23 M2 FAIL step=B6 reason=psp_autoload", "B7 teardown complete", "Exit X0: Returning EFI_SUCCESS."],
     ["B6 ok", "NV23 M2 PASS"]),
]

OVMF_PAIRS = [
    ("/usr/share/OVMF/OVMF_CODE_4M.fd", "/usr/share/OVMF/OVMF_VARS_4M.fd"),
    ("/usr/share/OVMF/OVMF_CODE.fd", "/usr/share/OVMF/OVMF_VARS.fd"),
    ("/usr/share/edk2/x64/OVMF_CODE.4m.fd", "/usr/share/edk2/x64/OVMF_VARS.4m.fd"),
    ("/usr/share/edk2/x64/OVMF_CODE.fd", "/usr/share/edk2/x64/OVMF_VARS.fd"),
]


def has_iso_tools():
    return all(shutil.which(t) for t in ("mkfs.fat", "mcopy", "mmd", "xorriso", "sgdisk"))


def resolve_ovmf():
    for c, v in OVMF_PAIRS:
        if Path(c).exists() and Path(v).exists():
            return c, v
    raise FileNotFoundError("OVMF firmware not found")


def boot_vvfat(efi_path, log_path, qflags):
    import selectors
    import time

    ovmf_code, ovmf_vars = resolve_ovmf()
    with tempfile.TemporaryDirectory(prefix="nv23-m2-vvfat-") as tmp:
        esp = Path(tmp) / "esp"
        (esp / "EFI" / "BOOT").mkdir(parents=True)
        shutil.copyfile(efi_path, esp / "EFI" / "BOOT" / "BOOTX64.EFI")
        vars_path = Path(tmp) / "vars.fd"
        shutil.copyfile(ovmf_vars, vars_path)

        iommu = "--iommu" in qflags
        edu = "--edu" in qflags
        key = "--key" in qflags
        machine = "q35,accel=tcg" + (",kernel-irqchip=split" if iommu else "")
        args = [
            "qemu-system-x86_64", "-machine", machine, "-cpu", "max", "-m", "2G", "-smp", "1",
            "-display", "none", "-vga", "std", "-serial", "stdio", "-monitor", "none", "-net", "none",
            "-no-reboot",
            "-drive", f"if=pflash,unit=0,format=raw,readonly=on,file={ovmf_code}",
            "-drive", f"if=pflash,unit=1,format=raw,file={vars_path}",
            "-drive", f"file=fat:ro:{esp},format=raw,readonly=on,if=virtio",
        ]
        if iommu:
            args += ["-device", "intel-iommu,intremap=on,caching-mode=on"]
        if edu:
            args += ["-device", "edu"]

        log = bytearray()
        start = time.monotonic()
        proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        sel = selectors.DefaultSelector()
        sel.register(proc.stdout, selectors.EVENT_READ)
        kind = "timeout"
        pressed = False
        returned_at = None
        try:
            while time.monotonic() - start < 120:
                if returned_at and time.monotonic() - returned_at > 2:
                    kind = "returned"
                    break
                if not sel.select(0.25):
                    if proc.poll() is not None:
                        kind = "qemu-exit"
                        break
                    continue
                chunk = proc.stdout.read1(65536) if hasattr(proc.stdout, "read1") else proc.stdout.read(4096)
                if not chunk:
                    kind = "qemu-exit"
                    break
                log += chunk
                if key and not pressed and b"Holding for capture" in log:
                    time.sleep(0.5)
                    proc.stdin.write(b"\r")
                    proc.stdin.flush()
                    pressed = True
                if returned_at is None and b"Returning EFI_SUCCESS" in log:
                    returned_at = time.monotonic()
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
        log_path.write_bytes(log)
        return f"{kind} after {time.monotonic() - start:.0f} s, bytes={len(log)}"


def run_case(case, use_vvfat):
    name, tag, defs, media, qflags, must, must_not = case
    log_path = LOG_DIR / f"{name}.log"
    out_dir = ROOT / f"build/nv23-m2{tag}"
    if use_vvfat:
        qout = boot_vvfat(out_dir / "BOOTX64.EFI", log_path, qflags)
    else:
        r = subprocess.run(
            ["python3", "tests/bmb_qemu.py", str(out_dir / media), str(log_path), *qflags, "--timeout", "120"],
            cwd=ROOT, capture_output=True, text=True
        )
        qout = (r.stdout + r.stderr).strip()

    raw = log_path.read_bytes().decode("latin-1")
    text = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", raw).replace("\r", "")
    bad = []
    if not qout.startswith("returned"):
        bad.append(f"unexpected exit: {qout}")
    for line in must:
        if line not in text:
            bad.append(f"missing {line!r}")
    for line in must_not:
        if line in text:
            bad.append(f"unexpected {line!r}")
    return name, qout, bad


def main():
    jobs = int(sys.argv[sys.argv.index("--jobs") + 1]) if "--jobs" in sys.argv else 4
    vvfat_opt = "--vvfat" in sys.argv
    if "--only" in sys.argv:
        idx = sys.argv.index("--only") + 1
        only = {x for x in sys.argv[idx:] if not x.startswith("--")}
        selected = [c for c in CASES if c[0] in only]
    else:
        selected = CASES

    use_vvfat = vvfat_opt or not has_iso_tools()
    if use_vvfat and not vvfat_opt:
        print("NOTE: mkfs.fat/mcopy/xorriso/sgdisk not all installed; using QEMU VVFAT boot fallback.")
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    built = set()
    for name, tag, defs, media, *_ in selected:
        target = f"build/nv23-m2{tag}/BOOTX64.EFI" if use_vvfat else f"build/nv23-m2{tag}/{media}"
        if target in built:
            continue
        built.add(target)
        cmd = ["make", "-C", str(ROOT), target, f"NV23_M2_TAG={tag}", f"NV23_M2_DEFS={defs}"]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            print(f"FAIL build {target}:\n{r.stdout}\n{r.stderr}", file=sys.stderr)
            sys.exit(1)

    fails = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        futs = [pool.submit(run_case, c, use_vvfat) for c in selected]
        for fut in futs:
            name, qout, bad = fut.result()
            if bad:
                fails += 1
                print(f"FAIL {name}: {qout}")
                for b in bad:
                    print(f"  - {b}")
            else:
                print(f"PASS {name}: {qout}")

    print(f"{'PASS' if not fails else 'FAIL'}: nv23 M2 QEMU/OVMF sim suite ({len(selected) - fails}/{len(selected)})")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
