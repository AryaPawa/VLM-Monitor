"""Sanity check of the GPU stack inside a job: python scripts/check_gpu.py"""
import torch

assert torch.cuda.is_available(), "CUDA not available: wrong torch build, no GPU in the job, or driver too old"
n = torch.cuda.device_count()
for i in range(n):
    p = torch.cuda.get_device_properties(i)
    print(f"cuda:{i} {p.name} {p.total_memory / 2**30:.0f} GiB cc {p.major}.{p.minor}")
x = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
y = (x @ x).float().sum().item()
q = torch.randn(1, 8, 512, 64, device="cuda", dtype=torch.bfloat16)
torch.nn.functional.scaled_dot_product_attention(q, q, q, is_causal=True)
torch.cuda.synchronize()
print(f"OK: {n} GPU(s), torch {torch.__version__}, CUDA runtime {torch.version.cuda}, bf16 matmul + SDPA work")
