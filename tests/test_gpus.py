"""Unit tests for gpus.py — the backend-neutral GPU names and RunPod sizing."""
import pytest

import gpus


class TestParse:
    def test_plain_name(self):
        assert gpus.parse_gpu("L40S") == ("L40S", 1, False)

    def test_count_and_exact_mark(self):
        assert gpus.parse_gpu("H100!:2") == ("H100", 2, True)
        assert gpus.parse_gpu("H100:4") == ("H100", 4, False)

    @pytest.mark.parametrize("bad", ["H100:x", "H100:0"])
    def test_bad_count(self, bad):
        with pytest.raises(gpus.GpuError):
            gpus.parse_gpu(bad)


class TestBackendGpu:
    def test_cpu_only(self):
        assert gpus.backend_gpu(None, "runpod") == (None, 0)
        assert gpus.backend_gpu("", "modal") == (None, 0)

    def test_modal_keeps_its_own_spelling(self):
        assert gpus.backend_gpu("H100", "modal") == ("H100", 1)
        assert gpus.backend_gpu("H100:2", "modal") == ("H100:2", 2)
        assert gpus.backend_gpu("H100!", "modal") == ("H100!", 1)

    def test_runpod_uses_catalog_ids(self):
        assert gpus.backend_gpu("L40S", "runpod") == ("NVIDIA L40S", 1)
        assert gpus.backend_gpu("H100:2", "runpod") == ("NVIDIA H100 PCIe", 2)

    def test_h100_is_the_cheapest_80gb_card_and_sxm_is_by_name(self):
        """`H100` is the PCIe card on RunPod ($2.89/h) and Modal's H100 (SXM, its
        only one); `H100-SXM` asks for the SXM card on both."""
        assert gpus.backend_gpu("H100", "runpod") == ("NVIDIA H100 PCIe", 1)
        assert gpus.backend_gpu("H100-SXM", "runpod") == ("NVIDIA H100 80GB HBM3", 1)
        assert gpus.backend_gpu("H100-SXM:2", "modal") == ("H100:2", 2)
        assert gpus.backend_gpu("H100-NVL", "runpod") == ("NVIDIA H100 NVL", 1)
        assert gpus.backend_gpu("RTX4090", "runpod") == ("NVIDIA GeForce RTX 4090", 1)

    def test_runpod_ignores_the_exact_mark(self):
        """RunPod never substitutes a GPU type, so `!` means nothing there."""
        assert gpus.backend_gpu("H100!", "runpod") == ("NVIDIA H100 PCIe", 1)

    def test_no_equivalent_is_an_error_naming_the_alternatives(self):
        with pytest.raises(gpus.GpuError, match="no runpod equivalent.*L40S"):
            gpus.backend_gpu("T4", "runpod")
        with pytest.raises(gpus.GpuError, match="no modal equivalent"):
            gpus.backend_gpu("H100-PCIe", "modal")

    def test_unknown_name_passes_through_as_a_native_id(self):
        assert gpus.backend_gpu("NVIDIA RTX A6000", "runpod") == ("NVIDIA RTX A6000", 1)

    def test_unknown_backend(self):
        with pytest.raises(gpus.GpuError):
            gpus.backend_gpu("L40S", "lambda")

    def test_every_runpod_gpu_in_the_table_has_a_price(self):
        for name, row in gpus.GPU_TABLE.items():
            if row["runpod"]:
                assert row["runpod"] in gpus.RUNPOD_GPU_USD_HR, name


class TestRunPodCpuShape:
    def test_smallest_pod(self):
        s = gpus.runpod_cpu_shape(None, None)
        assert (s["flavor"], s["vcpu"], s["ram_gb"]) == ("cpu3c", 2, 4)
        assert s["usd_hr"] == pytest.approx(0.06)

    def test_vcpu_is_a_power_of_two(self):
        assert gpus.runpod_cpu_shape(3, None)["vcpu"] == 4
        assert gpus.runpod_cpu_shape(16, None)["vcpu"] == 16

    def test_memory_picks_the_flavor(self):
        # toy-cpu: 4 cores, 16 GiB -> 4 GB/vCPU -> general purpose
        s = gpus.runpod_cpu_shape(4, 16384)
        assert (s["flavor"], s["vcpu"]) == ("cpu3g", 4)

    def test_memory_beyond_the_densest_flavor_raises_vcpu(self):
        s = gpus.runpod_cpu_shape(2, 64 * 1024)
        assert s["ram_gb"] >= 64 and s["flavor"] == "cpu3m"

    def test_disk_beyond_the_ceiling_raises_vcpu(self):
        s = gpus.runpod_cpu_shape(2, None, disk_gb=100)
        assert s["max_disk_gb"] >= 100

    def test_impossible_shape(self):
        with pytest.raises(gpus.GpuError):
            gpus.runpod_cpu_shape(64, None)


class TestHourly:
    def test_gpu_price_times_count(self):
        assert gpus.runpod_hourly_usd("L40S") == pytest.approx(1.09)
        assert gpus.runpod_hourly_usd("H100:2") == pytest.approx(2 * 2.89)
        assert gpus.runpod_hourly_usd("H100-SXM:2") == pytest.approx(2 * 4.39)

    def test_cpu_pod_price(self):
        assert gpus.runpod_hourly_usd(None, 4, 16384) == pytest.approx(0.16)

    def test_unknown_price_is_none(self):
        assert gpus.runpod_hourly_usd("NVIDIA RTX A6000") is None

    def test_per_gpu(self):
        assert gpus.per_gpu(16, 2) == 8 and gpus.per_gpu(5, 2) == 3
        assert gpus.per_gpu(None, 1) is None
