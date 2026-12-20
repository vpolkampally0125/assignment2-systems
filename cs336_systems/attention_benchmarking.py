import gc
import math
import statistics
import timeit

import torch
from einops import einsum

from cs336_basics.nn_utils import softmax

BATCH = 8
HEAD_DIMS = [16, 32, 64, 128]
SEQ_LENS = [256, 1024, 4096, 8192, 16384]
WARMUP = 10
ITERS = 100


def scaled_dot_product_attention(Q, K, V, mask=None):
    """Same math as cs336_basics.model.scaled_dot_product_attention (no NVTX ranges)."""
    d_k = K.shape[-1]
    attention_scores = einsum(Q, K, "... query d_k, ... key d_k -> ... query key") / math.sqrt(d_k)
    if mask is not None:
        attention_scores = torch.where(mask, attention_scores, float("-inf"))
    attention_weights = softmax(attention_scores, dim=-1)
    return einsum(attention_weights, V, "... query key, ... key d_v ->  ... query d_v")


class Progress:
    """Tracks how far one iteration got, so an OOM still reports what was measured before it."""

    def __init__(self):
        self.stage = "setup"
        self.mib_before_backward = None


def one_iteration(fn, Q, K, V, grad_out, progress):
    """One forward and one backward. Returns (forward_s, backward_s, mib_before_backward)."""
    # Drop gradients from the previous iteration so they neither pile up (extra add kernels,
    # different memory) nor count toward the memory reading below.
    Q.grad = K.grad = V.grad = None
    torch.cuda.synchronize()
    # Baseline already held (inputs, library workspaces, ...), so we can report only what forward adds.
    baseline_mib = torch.cuda.memory_allocated() / 2**20

    progress.stage = "forward"
    start = timeit.default_timer()
    out = fn(Q, K, V)
    torch.cuda.synchronize()  # Wait for the GPU to finish before measuring time
    forward_s = timeit.default_timer() - start

    # Memory added by forward, still held before backward: saved activations + output.
    progress.mib_before_backward = torch.cuda.memory_allocated() / 2**20 - baseline_mib

    progress.stage = "backward"
    start = timeit.default_timer()
    out.backward(grad_out)
    torch.cuda.synchronize()
    backward_s = timeit.default_timer() - start
    return forward_s, backward_s, progress.mib_before_backward


def benchmark(fn, seq_len, d):
    """Returns a dict. On OOM, 'oom' names the stage that failed and memory is whatever was measured."""
    progress = Progress()
    try:
        Q, K, V = (torch.randn(BATCH, seq_len, d, device="cuda", requires_grad=True) for _ in range(3))
        grad_out = torch.ones(BATCH, seq_len, d, device="cuda")
        for _ in range(WARMUP):  # the first compiled forward and backward calls compile, so keep them untimed
            one_iteration(fn, Q, K, V, grad_out, progress)
        results = [one_iteration(fn, Q, K, V, grad_out, progress) for _ in range(ITERS)]
    except torch.cuda.OutOfMemoryError:
        return {"oom": progress.stage, "memory": progress.mib_before_backward}
    finally:
        # Free everything before the next configuration, including tensors kept alive by a traceback.
        Q = K = V = grad_out = None
        gc.collect()
        torch.cuda.empty_cache()
    forward, backward, memory = zip(*results)
    return {
        "oom": None,
        "forward_ms": statistics.median(forward) * 1000,
        "backward_ms": statistics.median(backward) * 1000,
        "memory": statistics.mean(memory),
    }


def cell(result, key, fmt):
    if result["oom"] and key != "memory":
        return "OOM"
    if result["memory"] is None and key == "memory":
        return "OOM"
    return format(result[key], fmt)


print(f"batch={BATCH} fp32, no mask; times are medians over {ITERS} iterations; memory = MiB added by forward before backward")
header = f"{'seq':>6} {'d':>4} | {'fwd ms':>9} {'bwd ms':>9} {'mem MiB':>9} | {'c fwd ms':>9} {'c bwd ms':>9} {'c mem MiB':>9}"
print(header)
print("-" * len(header))
rows = []
for seq_len in SEQ_LENS:
    for d in HEAD_DIMS:
        eager = benchmark(scaled_dot_product_attention, seq_len, d)
        # Start from a clean compile cache and a fresh wrapper for every shape. Otherwise dynamo hits its
        # recompile limit after a few shapes and quietly falls back to running eager code.
        torch._dynamo.reset()
        compiled = benchmark(torch.compile(scaled_dot_product_attention), seq_len, d)
        row = (
            f"{seq_len:>6} {d:>4} | "
            f"{cell(eager, 'forward_ms', '9.3f'):>9} {cell(eager, 'backward_ms', '9.3f'):>9} {cell(eager, 'memory', '9.1f'):>9} | "
            f"{cell(compiled, 'forward_ms', '9.3f'):>9} {cell(compiled, 'backward_ms', '9.3f'):>9} {cell(compiled, 'memory', '9.1f'):>9}"
        )
        for label, r in (("eager", eager), ("compiled", compiled)):
            if r["oom"]:
                row += f"   [{label} OOM in {r['oom']}]"
        print(row, flush=True)
