"""
Wall-clock + GPU energy for one training run (worklog §9.1: report cost with results).

    with EnergyMeter(enabled=True) as em:
        ...train...
    em.result()  ->  {"wall_clock_s": ..., "gpu_energy_wh": ..., "energy_method": ...}

Energy source, in order of preference:
  1. NVML total-energy counter (`nvmlDeviceGetTotalEnergyConsumption`, millijoules since
     driver load; Volta and newer, incl. the RTX 4090) — exact difference start→end.
  2. NVML power sampling (`nvmlDeviceGetPowerUsage`) integrated in a background thread
     (1 s interval) — for GPUs without the counter.
  3. None — no NVIDIA GPU / `nvidia-ml-py` not installed; only wall-clock is reported.

Both NVML methods measure the WHOLE GPU (all processes) and sum over all visible GPUs,
so run nothing else on the card during the grid. CPU/RAM energy is not counted.
"""
from __future__ import annotations

import threading
import time


class EnergyMeter:
    def __init__(self, enabled: bool = True, interval_s: float = 1.0):
        self.enabled = enabled
        self.interval_s = interval_s
        self._nvml = None
        self._handles = []
        self._method = None
        self._e0 = None
        self._samples_j = 0.0
        self._stop = threading.Event()
        self._thread = None
        self._t0 = self._t1 = None

    # -- NVML setup ------------------------------------------------------------------
    def _init_nvml(self) -> None:
        if not self.enabled:
            return
        try:
            import pynvml  # provided by the `nvidia-ml-py` package
            pynvml.nvmlInit()
            n = pynvml.nvmlDeviceGetCount()
            self._handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(n)]
            self._nvml = pynvml
        except Exception:
            self._nvml = None
            return
        try:  # prefer the hardware energy counter
            self._e0 = sum(self._nvml.nvmlDeviceGetTotalEnergyConsumption(h)
                           for h in self._handles)
            self._method = "nvml_energy_counter"
        except Exception:
            self._method = "nvml_power_sampling"
            self._thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self) -> None:
        last = time.perf_counter()
        while not self._stop.wait(self.interval_s):
            now = time.perf_counter()
            try:
                watts = sum(self._nvml.nvmlDeviceGetPowerUsage(h) for h in self._handles) / 1000
                self._samples_j += watts * (now - last)
            except Exception:
                pass
            last = now

    # -- context manager -------------------------------------------------------------
    def __enter__(self) -> "EnergyMeter":
        self._init_nvml()
        self._t0 = time.perf_counter()
        if self._thread is not None:
            self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._t1 = time.perf_counter()
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=5)
        if self._method == "nvml_energy_counter":
            try:
                e1 = sum(self._nvml.nvmlDeviceGetTotalEnergyConsumption(h)
                         for h in self._handles)
                self._samples_j = (e1 - self._e0) / 1000.0   # mJ -> J
            except Exception:
                self._samples_j = float("nan")
        if self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except Exception:
                pass

    def result(self) -> dict:
        wall = (self._t1 or time.perf_counter()) - (self._t0 or time.perf_counter())
        out = {"wall_clock_s": round(wall, 1), "gpu_energy_wh": None, "energy_method": None}
        if self._method is not None:
            out["gpu_energy_wh"] = round(self._samples_j / 3600.0, 3)
            out["energy_method"] = self._method
        return out
