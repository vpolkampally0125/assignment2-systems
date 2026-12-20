import argparse
import contextlib
import gc
import statistics
import sys
import timeit
import types

# With --compile, replace nvtx with no-ops BEFORE importing the model: the annotations in model.py
# are third-party context managers that torch.compile can't trace (they split the model into
# several graphs), so they would make the compiled numbers unrepresentative.
COMPILE = "--compile" in sys.argv
if COMPILE:

    class _NoopRange:
        def __call__(self, fn):  # used as a decorator
            return fn

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    sys.modules["nvtx"] = types.SimpleNamespace(annotate=lambda *a, **k: _NoopRange())

import nvtx
import torch
import torch.nn.functional as F

import math

import cs336_basics.model
from cs336_basics.model import BasicsTransformerLM
from cs336_basics.nn_utils import softmax
from einops import einsum


def annotated_scaled_dot_product_attention(Q, K, V, mask=None):
    """Same math as cs336_basics.model.scaled_dot_product_attention, with NVTX ranges.

    The names start with "attn " so they don't collide with aten::softmax etc. in nsys filters.
    """
    d_k = K.shape[-1]
    with nvtx.annotate("attn scores", color="cyan"):
        attention_scores = einsum(Q, K, "... query d_k, ... key d_k -> ... query key") / math.sqrt(d_k)
    # The mask is deliberately outside all three ranges.
    if mask is not None:
        attention_scores = torch.where(mask, attention_scores, float("-inf"))
    with nvtx.annotate("attn softmax", color="yellow"):
        attention_weights = softmax(attention_scores, dim=-1)
    with nvtx.annotate("attn values matmul", color="green"):
        return einsum(attention_weights, V, "... query key, ... key d_v ->  ... query d_v")


# CausalMultiHeadSelfAttention looks this name up in the module at call time, so the swap takes effect.
if not COMPILE:
    cs336_basics.model.scaled_dot_product_attention = annotated_scaled_dot_product_attention

device = "cuda" if torch.cuda.is_available() else "cpu"

# Table 1 model sizes from the handout
SIZES = {
    "small":  dict(d_model=768,  d_ff=3072,  num_layers=12, num_heads=12),
    "medium": dict(d_model=1024, d_ff=4096,  num_layers=24, num_heads=16),
    "large":  dict(d_model=1280, d_ff=5120,  num_layers=36, num_heads=20),
    "xl":     dict(d_model=2560, d_ff=10240, num_layers=32, num_heads=32),
    "10B":    dict(d_model=4608, d_ff=12288, num_layers=50, num_heads=36),
}
MODES = ["forward", "forward_backward", "full"]


def benchmark(
    d_model=768,
    d_ff=3072,
    num_layers=12,
    num_heads=12,
    vocab_size=10000,
    context_length=512,
    batch_size=4,
    mode="forward_backward",  # "forward", "forward_backward", or "full" (adds optimizer step)
    w=5,   # warm-up steps
    n=10,  # timed steps
    precision="fp32",  # "fp32" (no autocast), "bf16" or "fp16" (torch.autocast on CUDA)
    snapshot_path=None,  # if set (CUDA only), dump a memory snapshot of one extra step to this path
    compile_model=False,  # wrap the whole model in torch.compile
    compile_optimizer=False,  # also compile optimizer.step() (by default it stays eager)
):
    lm = BasicsTransformerLM(vocab_size, context_length, d_model, num_layers, num_heads, d_ff).to(device)
    if compile_model:
        lm = torch.compile(lm)  # compiles on the first call, so the warm-up steps must absorb it
    optimizer = torch.optim.AdamW(lm.parameters(), lr=1e-4)
    optimizer_step = torch.compile(optimizer.step) if compile_optimizer else optimizer.step
    x = torch.randint(0, vocab_size, (batch_size, context_length), device=device)
    y = torch.randint(0, vocab_size, (batch_size, context_length), device=device)

    # Autocast covers forward and loss only; backward and the optimizer run outside it.
    # Parameters stay FP32 either way; autocast only casts op inputs.
    def autocast():
        if precision == "fp32" or device != "cuda":
            return contextlib.nullcontext()
        return torch.autocast(device_type="cuda", dtype={"bf16": torch.bfloat16, "fp16": torch.float16}[precision])

    def step():
        if mode == "forward":
            with torch.no_grad(), autocast():
                lm(x)
        else:
            optimizer.zero_grad(set_to_none=True)
            with autocast():
                logits = lm(x)
                loss = F.cross_entropy(logits.view(-1, vocab_size), y.view(-1))
            with nvtx.annotate("backward", color="orange"):
                loss.backward()
            if mode == "full":
                with nvtx.annotate("optimizer.step()", color="purple"):
                    optimizer_step()
        if device == "cuda":
            torch.cuda.synchronize()

    for _ in range(w):
        step()

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()  # so the peak covers the timed steps only

    times = []
    for _ in range(n):
        start = timeit.default_timer()
        step()
        times.append(timeit.default_timer() - start)

    peak_gib = torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else None

    # One extra step, outside the timed loop, so recording and dumping never affect the timings.
    if snapshot_path and device == "cuda":
        torch.cuda.memory._record_memory_history(max_entries=1000000)
        step()
        torch.cuda.memory._dump_snapshot(snapshot_path)
        torch.cuda.memory._record_memory_history(enabled=None)

    return statistics.mean(times), statistics.stdev(times), peak_gib


parser = argparse.ArgumentParser()
parser.add_argument("--size", choices=["all"] + list(SIZES), default="all")
parser.add_argument("--mode", choices=["all"] + MODES, default="all")
parser.add_argument("--w", type=int, default=5, help="warm-up steps")
parser.add_argument("--n", type=int, default=10, help="timed steps")
parser.add_argument("--context_length", type=int, default=512)
parser.add_argument("--batch_size", type=int, default=4)
parser.add_argument("--precision", choices=["fp32", "bf16", "fp16"], default="fp32", help="bf16/fp16 use torch.autocast")
parser.add_argument("--compile", action="store_true", help="torch.compile the whole model (disables NVTX ranges)")
parser.add_argument("--compile_optimizer", action="store_true", help="also torch.compile optimizer.step()")
parser.add_argument("--snapshot", default=None, help="path for a memory snapshot pickle (needs a single --size and --mode)")
args = parser.parse_args()
if args.snapshot and (args.size == "all" or args.mode == "all"):
    parser.error("--snapshot needs a single --size and a single --mode")

sizes = list(SIZES) if args.size == "all" else [args.size]
modes = MODES if args.mode == "all" else [args.mode]

print(f"device={device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))
print(f"w={args.w} n={args.n} context_length={args.context_length} batch_size={args.batch_size} precision={args.precision} compile={args.compile}")
for name in sizes:
    for mode in modes:
        try:
            mean, std, peak_gib = benchmark(
                **SIZES[name],
                context_length=args.context_length,
                batch_size=args.batch_size,
                mode=mode,
                w=args.w,
                n=args.n,
                precision=args.precision,
                snapshot_path=args.snapshot,
                compile_model=args.compile,
                compile_optimizer=args.compile_optimizer,
            )
            peak = f"  peak_mem={peak_gib:6.2f} GiB" if peak_gib is not None else ""
            print(f"{name:6s} {mode:17s} mean={mean * 1000:9.2f} ms  std={std * 1000:7.2f} ms{peak}", flush=True)
        except torch.cuda.OutOfMemoryError:
            print(f"{name:6s} {mode:17s} OOM", flush=True)
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()