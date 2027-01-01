"""Resource observations for a future explicit run; no training or imports of torch."""
import os
import platform
import time

from .parameters import tensor_bytes


def process_peak_rss():
    """Lifetime process high-water RSS; cannot be reset per experiment."""
    system = platform.system()
    if system in ("Linux", "Darwin"):
        try:
            import resource
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            return int(peak if system == "Darwin" else peak * 1024)
        except (ImportError, OSError): return None
    if system == "Windows":
        try:
            import ctypes
            from ctypes import wintypes
            class Counters(ctypes.Structure):
                _fields_ = [("cb",wintypes.DWORD),("PageFaultCount",wintypes.DWORD),
                            *[(n,ctypes.c_size_t) for n in ("PeakWorkingSetSize","WorkingSetSize","QuotaPeakPagedPoolUsage",
                              "QuotaPagedPoolUsage","QuotaPeakNonPagedPoolUsage","QuotaNonPagedPoolUsage","PagefileUsage","PeakPagefileUsage")]]
            kernel = ctypes.WinDLL("kernel32",use_last_error=True)
            kernel.GetCurrentProcess.restype = wintypes.HANDLE
            psapi = ctypes.WinDLL("psapi",use_last_error=True)
            psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE,ctypes.POINTER(Counters),wintypes.DWORD]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            counters = Counters();counters.cb = ctypes.sizeof(counters)
            if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(),ctypes.byref(counters),counters.cb): return None
            return int(counters.PeakWorkingSetSize)
        except (AttributeError, OSError): return None
    return None


class RunObservation:
    def __init__(self, torch, device):
        self.torch, self.device = torch, device

    def start(self):
        if self.device == "cuda":
            self.torch.cuda.synchronize()
            self.torch.cuda.reset_peak_memory_stats()
        self.start_time = time.perf_counter()

    def finish(self):
        if self.device == "cuda": self.torch.cuda.synchronize()
        return {"measured_run_wall_seconds": time.perf_counter() - self.start_time,
                "cuda_peak_allocated_bytes": int(self.torch.cuda.max_memory_allocated()) if self.device == "cuda" else None,
                "cuda_peak_reserved_bytes": int(self.torch.cuda.max_memory_reserved()) if self.device == "cuda" else None,
                "process_lifetime_peak_rss_bytes": process_peak_rss(),
                "pid": os.getpid(),
                "note": "Wall time covers runner call including evaluation/saving, excludes downloads, final re-evaluation/checkpoint and report export. RSS is process-lifetime, not per-run."}


def method_state_bytes(ewc):
    return 0 if ewc is None else tensor_bytes([*ewc.fisher.values(), *ewc.star.values()])
