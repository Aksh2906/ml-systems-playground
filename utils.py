import time
import torch

def start_timer():
    return time.perf_counter()

def end_timer(start):
    return time.perf_counter() - start

def log_gpu_memory():
    if torch.cuda.is_available():
        print("Allocated:", torch.cuda.memory_allocated() / 1024**2, "MB")
        print("Reserved:", torch.cuda.memory_reserved() / 1024**2, "MB")
