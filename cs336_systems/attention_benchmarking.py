import torch
from einops import einsum
import math
from cs336_basics.nn_utils import softmax
import timeit
import statistics

Q = torch.randn(8, 256, 16, device="cuda", dtype=torch.float32, requires_grad=True)
K = torch.randn(8, 256, 16, device="cuda", dtype=torch.float32, requires_grad=True)
V = torch.randn(8, 256, 16, device="cuda", dtype=torch.float32, requires_grad=True)


def scaled_dot_product_attention(Q, K, V, mask=None):
    """Same math as cs336_basics.model.scaled_dot_product_attention (no NVTX ranges)."""
    d_k = K.shape[-1]
    attention_scores = einsum(Q, K, "... query d_k, ... key d_k -> ... query key") / math.sqrt(d_k)
    if mask is not None:
        attention_scores = torch.where(mask, attention_scores, float("-inf"))
    attention_weights = softmax(attention_scores, dim=-1)
    return einsum(attention_weights, V, "... query key, ... key d_v ->  ... query d_v")


# Create the compiled version once; the first call to it triggers compilation.
compiled_attention = torch.compile(scaled_dot_product_attention)

for _ in range(10):
    scaled_dot_product_attention(Q, K, V)  # Warmup
torch.cuda.synchronize()

times = []
for _ in range(100):
    start = timeit.default_timer()
    scaled_dot_product_attention(Q, K, V)
    torch.cuda.synchronize()  # Wait for the GPU to finish before measuring time
    times.append(timeit.default_timer() - start)

for _ in range(10):
    compiled_attention(Q, K, V)  # Warmup: the first call compiles, so it must not be timed
torch.cuda.synchronize()

compiled_times = []
for _ in range(100):
    start = timeit.default_timer()
    compiled_attention(Q, K, V)
    torch.cuda.synchronize()  # Wait for the GPU to finish before measuring time
    compiled_times.append(timeit.default_timer() - start)

print(f"Uncompiled: mean {statistics.mean(times) * 1000:.3f} ms, std {statistics.stdev(times) * 1000:.3f} ms")
print(f"Compiled:   mean {statistics.mean(compiled_times) * 1000:.3f} ms, std {statistics.stdev(compiled_times) * 1000:.3f} ms")