#!/usr/bin/env python3
"""Probe this machine and emit a hardware passport for Agent Laboratory.

The distributed design (docs/DISTRIBUTED.md, docs/HARDWARE.md) is
hardware-centered: nodes advertise a *passport* (what silicon, how much
memory of what kind/bandwidth, which runtime, measured where possible)
and only claim tasks whose resource envelope fits. This script produces
that passport as JSON on stdout, using only the stdlib, so it runs
anywhere (`uv run python3 scripts/hardware_probe.py`).

Memory-bandwidth figures for recognised chips are public-spec values
(marked "spec") — treat them as claims to be replaced by signed
benchmarks (see docs/HARDWARE.md). Everything else is probed live.

Passport fields are self-attested claims by the probing lab until
canary-verified: bandwidth and any ``benchmark_tok_s`` figure are
unverified assertions (``benchmark_source`` records their provenance,
currently ``"none-speculative"`` when no benchmark has been run),
not protocol-trusted measurements. Downstream matching should prefer
canary-verified benchmarks and discount spec-only passports; fits may
require a benchmark when the task envelope asks for one.

External probe commands (``sysctl``, ``nvidia-smi``, ``rocm-smi``) are
resolved via ``PATH`` and their output is trusted as-is on that basis;
numbers parsed from them are guarded (see ``_int_or_none``) so malformed
or non-numeric output degrades to ``None`` instead of crashing.
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import subprocess
import sys


def _run(cmd: list[str]) -> str:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        return out.stdout.strip()
    except Exception:
        return ""


# Public-spec memory bandwidth (GB/s) keyed by substring of the device name,
# checked in order. Approximate by design; passports should supersede with
# measured benchmarks.
BANDWIDTH_SPEC = [
    ("M4 Max", 546, "apple"),
    ("M4 Pro", 273, "apple"),
    ("M4", 120, "apple"),
    ("M3 Max", 400, "apple"),
    ("M3 Pro", 150, "apple"),
    ("M3", 100, "apple"),
    ("M2 Ultra", 800, "apple"),
    ("M2 Max", 400, "apple"),
    ("M2 Pro", 200, "apple"),
    ("M2", 100, "apple"),
    ("M1 Ultra", 800, "apple"),
    ("M1 Max", 400, "apple"),
    ("M1 Pro", 200, "apple"),
    ("M1", 68, "apple"),
    ("RTX 5090", 1792, "nvidia"),
    ("RTX 5080", 960, "nvidia"),
    ("RTX 4090", 1008, "nvidia"),
    ("RTX 4080", 717, "nvidia"),
    ("RTX 3090", 936, "nvidia"),
    ("RTX 3080", 760, "nvidia"),
    ("H200", 4800, "nvidia"),
    ("H100", 3350, "nvidia"),
    ("A100-SXM4-80GB", 1935, "nvidia"),
    ("A100-SXM4-40GB", 1555, "nvidia"),
    ("A100", 1555, "nvidia"),
    ("V100", 900, "nvidia"),
    ("MI300X", 5300, "amd"),
    ("MI250X", 3277, "amd"),
]


def bandwidth_for(device_name: str) -> tuple[float | None, str | None]:
    """Return (GB/s, vendor) from the spec table, or (None, None).

    Longest matching key wins — substring order alone would match
    "A100-SXM4-80GB" against the Apple "M4" entry.
    """
    matches = [(len(k), gb_s, vendor) for k, gb_s, vendor in BANDWIDTH_SPEC if k in device_name]
    if not matches:
        return None, None
    _, gb_s, vendor = max(matches)
    return float(gb_s), vendor


def gib(n_bytes: int) -> float:
    return round(n_bytes / (1024**3), 2)


def _int_or_none(value: object) -> int | None:
    """Parse ``value`` as int, returning None on any non-numeric input.

    Guards ``sysctl`` (and similar PATH-resolved probe) output, which may
    be empty, missing, or non-numeric on unexpected hardware/OS versions;
    probe_apple must never crash on such output.
    """
    try:
        return int(str(value).strip())
    except (TypeError, ValueError, AttributeError):
        return None


def probe_apple() -> dict:
    brand = _run(["sysctl", "-n", "machdep.cpu.brand_string"])
    mem_bytes = _int_or_none(_run(["sysctl", "-n", "hw.memsize"]))
    perf_cores = _run(["sysctl", "-n", "hw.perflevel0.physicalcpu"])
    eff_cores = _run(["sysctl", "-n", "hw.perflevel1.physicalcpu"])
    bw, vendor = bandwidth_for(brand)
    return {
        "device": brand or "Apple Silicon",
        "vendor": vendor or "apple",
        "class": "apple-silicon-unified",
        "memory_gb": gib(mem_bytes) if mem_bytes else None,
        "memory_bytes": mem_bytes or None,
        "memory_kind": "unified (shared CPU/GPU/ANE pool)",
        "bandwidth_gbps_spec": bw,
        "bandwidth_source": "public spec, unverified" if bw else None,
        "cpu_performance_cores": _int_or_none(perf_cores),
        "cpu_efficiency_cores": _int_or_none(eff_cores),
        "gpu": "integrated Apple GPU (Metal / MLX)",
        "interconnect": "on-package (unified memory)",
    }


def probe_nvidia() -> dict | None:
    out = _run([
        "nvidia-smi",
        "--query-gpu=name,memory.total,compute_capability",
        "--format=csv,noheader,nounits",
    ])
    if not out:
        return None
    first = out.splitlines()[0].split(",")
    name = first[0].strip()
    mem_gib = round(int(first[1]) / 1024, 2) if len(first) > 1 and first[1].strip().isdigit() else None
    cc = first[2].strip() if len(first) > 2 else None
    bw, vendor = bandwidth_for(name)
    return {
        "device": name,
        "vendor": vendor or "nvidia",
        "class": "nvidia-cuda",
        "memory_gb": mem_gib,
        "memory_kind": "GDDR/HBM (discrete, PCIe/NVLink-attached)",
        "bandwidth_gbps_spec": bw,
        "bandwidth_source": "public spec, unverified" if bw else None,
        "compute_capability": cc,
        "interconnect": "PCIe / NVLink / NVSwitch (see docs/HARDWARE.md)",
    }


def probe_amd() -> dict | None:
    out = _run(["rocm-smi", "--showproductname", "--showmeminfo", "vram"])
    if not out or "command not found" in out:
        return None
    bw, vendor = bandwidth_for(out)
    return {
        "device": out.splitlines()[0][:120],
        "vendor": vendor or "amd",
        "class": "amd-rocm",
        "memory_kind": "HBM (discrete)",
        "bandwidth_gbps_spec": bw,
        "bandwidth_source": "public spec, unverified" if bw else None,
    }


def recommend(passport: dict) -> dict:
    """AgentLab/OLMoE runtime recommendation for this hardware class.

    OLMoE-1B-7B reference sizes: BF16 weights 13.8 GB, FP8 6.9 GB,
    4-bit ~4.3 GB; KV 128 KiB/token BF16, 64 KiB/token FP8 (docs/OLMOE.md).
    """
    cls = passport.get("class")
    mem = passport.get("memory_gb") or 0
    env = {}
    if cls == "apple-silicon-unified":
        # Unified memory: weights+KV share one pool; BF16 (13.8GB) fits
        # comfortably in >=24GB, Q4/Q6 GGUF via llama.cpp/MLX beyond that.
        runtime = "llama.cpp (Metal) or MLX — see scripts/serve_olmoe_llamacpp.sh"
        env = {
            "OLMOE_BASE_URL": "http://localhost:8080/v1",
            "OLMOE_MODEL": "allenai/OLMoE-1B-7B-0125-Instruct",
        }
        dtype = "bf16 weights via GGUF Q6_K/Q8_0, or Q4_K_M for headroom" if mem >= 24 else "GGUF Q4_K_M"
    elif cls == "nvidia-cuda":
        cc = passport.get("compute_capability") or ""
        major = int(cc.split(".")[0]) if cc.split(".")[0].isdigit() else 0
        if major >= 9:  # Hopper/Blackwell: FP8 tensor cores
            runtime = "vLLM or SGLang — scripts/serve_olmoe_vllm.sh / serve_olmoe_sglang.sh"
            dtype = "fp8 (blockwise) preferred; bf16 if memory is ample"
        elif major == 8:  # Ampere (A100): no FP8 tensor cores
            runtime = "vLLM (AWQ/GPTQ Marlin or bf16) — scripts/serve_olmoe_vllm.sh"
            dtype = "bf16, or INT8/INT4 weight-only (Marlin/AWQ); FP8 is weight-only fallback"
        elif major == 7:  # Volta (V100): FP16 tensor only, no BF16/FlashAttn-2
            runtime = "PyTorch training (AMP fp16) / preprocessing / replication — not modern serving stacks"
            dtype = "fp16 + GradScaler with fp32 master weights (NO bf16/fp8 tensor paths on SM70)"
        else:
            runtime = "vLLM (bf16) — scripts/serve_olmoe_vllm.sh"
            dtype = "bf16"
        env = {
            "OLMOE_BASE_URL": "http://localhost:8000/v1",
            "OLMOE_MODEL": "allenai/OLMoE-1B-7B-0125-Instruct",
        }
    elif cls == "amd-rocm":
        runtime = "vLLM (ROCm build)"
        dtype = "fp8 or bf16 depending on generation"
        env = {"OLMOE_BASE_URL": "http://localhost:8000/v1"}
    else:
        runtime = "llama.cpp (CPU, GGUF Q4 + --cpu-moe expert tiering) — scripts/serve_olmoe_llamacpp.sh"
        dtype = "GGUF Q4_K_M, experts tiered to RAM"
        env = {"OLMOE_BASE_URL": "http://localhost:8080/v1"}
    return {"recommended_runtime": runtime, "recommended_precision": dtype, "env": env}


def build_passport() -> dict:
    system = platform.system()
    passport: dict = {
        "schema": "agentlab-hardware-passport/1",
        "os": system,
        "arch": platform.machine(),
        "python": sys.version.split()[0],
        # No measured benchmark yet: self-attested/spec-only until canary-verified.
        "benchmark_tok_s": None,
        "benchmark_source": "none-speculative",
        "energy_tok_per_watt": None,
    }
    if system == "Darwin":
        passport.update(probe_apple())
    else:
        gpu = probe_nvidia() or probe_amd()
        if gpu:
            passport.update(gpu)
        else:
            mem_bytes = 0
            try:
                with open("/proc/meminfo") as fh:
                    for line in fh:
                        if line.startswith("MemTotal:"):
                            mem_bytes = int(line.split()[1]) * 1024
                            break
            except OSError:
                pass
            passport.update({
                "device": platform.processor() or "unknown CPU",
                "vendor": "cpu",
                "class": "cpu-only",
                "memory_gb": gib(mem_bytes) if mem_bytes else None,
                "memory_kind": "system RAM",
            })
    passport.update(recommend(passport))
    return passport


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--slug", action="store_true",
                    help="print only a passport slug, e.g. apple-m4-pro-48gb")
    args = ap.parse_args()
    passport = build_passport()
    if args.slug:
        name = re.sub(r"[^a-z0-9]+", "-", passport["device"].lower()).strip("-")
        mem = passport.get("memory_gb")
        print(f"{name}-{int(mem)}gb" if mem else name)
        return 0
    print(json.dumps(passport, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
