"""Backend-neutral GPU names, and what each backend calls them.

A preset names a GPU once, in neutral terms (``"L40S"``, ``"H100:2"``), and each
backend translates it: Modal takes its own type string, RunPod takes a GPU type
id from ``GET /v2/catalog/gpus``. The neutral names are Modal's historical ones,
so every existing preset is already written in them.

Spec grammar: ``NAME[!][:COUNT]``.

* ``COUNT`` is the number of cards (default 1).
* A trailing ``!`` means "exactly this card": Modal otherwise may serve an
  ``H100`` request on an H200, and ``H100!`` opts out. RunPod never substitutes
  one GPU type for another, so it ignores the mark.

A name that is not in the table is passed through unchanged, so a backend's own
id (``"NVIDIA H100 PCIe"``) still works for a one-off.

RunPod prices are the secure on-demand list prices per card from
``GET /v2/catalog/gpus`` on 2026-12-07; on RunPod the GPU price already includes
the pod's CPU and memory. ``RUNPOD_CPU_FLAVORS`` is the CPU catalog
(``GET /v2/catalog/cpus``) for CPU-only pods. Prices drive estimates only — the
catalog is the authority, and prices change.
"""
from __future__ import annotations

import math

#: neutral name -> per-backend GPU id (None: that backend has no equivalent).
GPU_TABLE: dict[str, dict[str, str | None]] = {
    "T4":        {"modal": "T4",        "runpod": None},
    "L4":        {"modal": "L4",        "runpod": "NVIDIA L4"},
    "A10G":      {"modal": "A10G",      "runpod": None},
    "L40S":      {"modal": "L40S",      "runpod": "NVIDIA L40S"},
    # RunPod only, 24 GB: the one card US-IL-1 (the standing network volumes' data
    # center) stocked on 2026-12-14, so a job that mounts them can be placed there.
    "RTX4090":   {"modal": None,        "runpod": "NVIDIA GeForce RTX 4090"},
    # RunPod lists the 40 GB A100 on community cloud only; secure-only policy.
    "A100-40GB": {"modal": "A100-40GB", "runpod": None},
    "A100-80GB": {"modal": "A100-80GB", "runpod": "NVIDIA A100-SXM4-80GB"},
    # "H100" is the cheapest 80 GB H100 each backend offers: Modal's only H100 is
    # the SXM card; on RunPod it is the PCIe card ($2.89/h against $4.39/h).
    "H100":      {"modal": "H100",      "runpod": "NVIDIA H100 PCIe"},
    # The SXM card by name: Modal's H100, RunPod's "NVIDIA H100 80GB HBM3".
    "H100-SXM":  {"modal": "H100",      "runpod": "NVIDIA H100 80GB HBM3"},
    # RunPod-only H100 variants by name; Modal does not offer them.
    "H100-PCIe": {"modal": None,        "runpod": "NVIDIA H100 PCIe"},
    "H100-NVL":  {"modal": None,        "runpod": "NVIDIA H100 NVL"},
    "H200":      {"modal": "H200",      "runpod": "NVIDIA H200"},
    "B200":      {"modal": "B200",      "runpod": "NVIDIA B200"},
}

#: RunPod secure on-demand $/h per card (catalog, 2026-12-07). Includes CPU + RAM.
RUNPOD_GPU_USD_HR: dict[str, float] = {
    "NVIDIA L4": 0.69,
    "NVIDIA L40S": 1.09,
    "NVIDIA GeForce RTX 4090": 0.89,     # catalog, 2026-12-14
    "NVIDIA A100-SXM4-80GB": 2.19,
    "NVIDIA H100 80GB HBM3": 4.39,
    "NVIDIA H100 PCIe": 2.89,
    "NVIDIA H100 NVL": 3.19,
    "NVIDIA H200": 5.29,
    "NVIDIA B200": 8.99,
}

#: RunPod CPU flavors (catalog, 2026-12-07), cheapest RAM-per-vCPU first:
#: (id, GB RAM per vCPU, secure $/h per vCPU, max container disk GB per vCPU).
RUNPOD_CPU_FLAVORS: list[tuple[str, float, float, int]] = [
    ("cpu3c", 2, 0.03, 10),
    ("cpu3g", 4, 0.04, 10),
    ("cpu3m", 8, 0.055, 10),
]
RUNPOD_CPU_VCPU_MIN, RUNPOD_CPU_VCPU_MAX = 2, 32

BACKENDS = ("modal", "runpod")


class GpuError(ValueError):
    """A GPU spec a backend cannot serve."""


def parse_gpu(spec: str) -> tuple[str, int, bool]:
    """``"H100!:2"`` / ``"H100:2"`` -> ``("H100", 2, exact)``."""
    name, _, count = spec.partition(":")
    exact = name.endswith("!")
    name = name.removesuffix("!")
    try:
        n = int(count) if count else 1
    except ValueError as e:
        raise GpuError(f"bad GPU count in {spec!r}") from e
    if n < 1:
        raise GpuError(f"bad GPU count in {spec!r}")
    return name, n, exact


def backend_gpu(spec: str | None, backend: str) -> tuple[str | None, int]:
    """The backend's own GPU id and the card count for a neutral ``spec``.

    ``(None, 0)`` for a CPU-only spec. For Modal the result is the string Modal's
    ``gpu=`` argument takes, count and ``!`` included (``"H100!:2"``); for RunPod
    it is the catalog GPU id, with the count returned separately.
    """
    if backend not in BACKENDS:
        raise GpuError(f"unknown backend {backend!r} (expected one of {BACKENDS})")
    if not spec:
        return None, 0
    name, n, exact = parse_gpu(spec)
    row = GPU_TABLE.get(name)
    if row is None:
        # Not a neutral name: assume it is already the backend's own id.
        native = name
    else:
        native = row.get(backend)
        if native is None:
            have = sorted(k for k, v in GPU_TABLE.items() if v.get(backend))
            raise GpuError(f"GPU {name!r} has no {backend} equivalent. "
                           f"{backend} offers: {', '.join(have)}")
    if backend == "modal":
        s = native + ("!" if exact else "")
        return (f"{s}:{n}" if n > 1 else s), n
    return native, n


def runpod_cpu_shape(cpu: float | None, memory_mib: int | None,
                     disk_gb: int | None = None) -> dict:
    """The smallest RunPod CPU pod that gives at least ``cpu`` cores,
    ``memory_mib`` of RAM and ``disk_gb`` of container disk.

    RunPod sizes a CPU pod by flavor and a power-of-two vCPU count; RAM and the
    container-disk ceiling follow from those. Returns
    ``{"flavor", "vcpu", "ram_gb", "max_disk_gb", "usd_hr"}``.
    """
    want_cpu = max(float(cpu or 0), RUNPOD_CPU_VCPU_MIN)
    want_ram = (memory_mib or 0) / 1024
    want_disk = disk_gb or 0
    vcpu = RUNPOD_CPU_VCPU_MIN
    while vcpu < want_cpu:
        vcpu *= 2
    while vcpu <= RUNPOD_CPU_VCPU_MAX:
        for flavor, ram_per, usd_per, disk_per in RUNPOD_CPU_FLAVORS:
            if ram_per * vcpu >= want_ram and disk_per * vcpu >= want_disk:
                return {"flavor": flavor, "vcpu": vcpu, "ram_gb": ram_per * vcpu,
                        "max_disk_gb": disk_per * vcpu,
                        "usd_hr": round(usd_per * vcpu, 4)}
        vcpu *= 2
    raise GpuError(f"no RunPod CPU pod has {want_cpu:g} vCPU, {want_ram:g} GB RAM and "
                   f"{want_disk} GB disk (max {RUNPOD_CPU_VCPU_MAX} vCPU)")


def runpod_hourly_usd(spec: str | None, cpu: float | None = None,
                      memory_mib: int | None = None,
                      disk_gb: int | None = None) -> float | None:
    """Estimated $/h of a RunPod pod: GPU price x count (CPU and RAM included),
    or the CPU pod's price. None if the GPU's price is not in the table."""
    gpu_id, n = backend_gpu(spec, "runpod")
    if gpu_id is None:
        return runpod_cpu_shape(cpu, memory_mib, disk_gb)["usd_hr"]
    rate = RUNPOD_GPU_USD_HR.get(gpu_id)
    return None if rate is None else rate * n


def per_gpu(total: float | None, count: int) -> int | None:
    """Ceil of ``total / count`` — RunPod's GPU placement filters are per card."""
    if total is None or not count:
        return None
    return max(1, math.ceil(float(total) / count))
