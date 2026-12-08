"""The CUDA device wrapper. torch imports inside the constructor."""

from __future__ import annotations


class TorchDevice:
    def __init__(self):
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available in this environment.")
        self.torch = torch

    def free_bytes(self) -> int:
        free, _total = self.torch.cuda.mem_get_info()
        return int(free)

    def peak_bytes(self) -> int:
        return int(self.torch.cuda.max_memory_allocated())

    def allocated_bytes(self) -> int:
        return int(self.torch.cuda.memory_allocated())

    def reset_peak(self) -> None:
        self.torch.cuda.reset_peak_memory_stats()

    def empty_cache(self) -> None:
        self.torch.cuda.empty_cache()
