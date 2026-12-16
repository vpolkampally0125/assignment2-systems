import argparse
import gc
import statistics
import timeit

import torch
import torch.nn.functional as F

from cs336_basics.model import BasicsTransformerLM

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
):
    lm = BasicsTransformerLM(vocab_size, context_length, d_model, num_layers, num_heads, d_ff).to(device)
    optimizer = torch.optim.AdamW(lm.parameters(), lr=1e-4)
    x = torch.randint(0, vocab_size, (batch_size, context_length), device=device)
    y = torch.randint(0, vocab_size, (batch_size, context_length), device=device)

    def step():
        if mode == "forward":
            with torch.no_grad():
                lm(x)
        else:
            optimizer.zero_grad(set_to_none=True)
            logits = lm(x)
            loss = F.cross_entropy(logits.view(-1, vocab_size), y.view(-1))
            loss.backward()
            if mode == "full":
                optimizer.step()
        if device == "cuda":
            torch.cuda.synchronize()

    for _ in range(w):
        step()

    times = []
    for _ in range(n):
        start = timeit.default_timer()
        step()
        times.append(timeit.default_timer() - start)

    return statistics.mean(times), statistics.stdev(times)


parser = argparse.ArgumentParser()
parser.add_argument("--size", choices=["all"] + list(SIZES), default="all")
parser.add_argument("--mode", choices=["all"] + MODES, default="all")
parser.add_argument("--w", type=int, default=5, help="warm-up steps")
parser.add_argument("--n", type=int, default=10, help="timed steps")
parser.add_argument("--context_length", type=int, default=512)
parser.add_argument("--batch_size", type=int, default=4)
args = parser.parse_args()

sizes = list(SIZES) if args.size == "all" else [args.size]
modes = MODES if args.mode == "all" else [args.mode]

print(f"device={device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))
print(f"w={args.w} n={args.n} context_length={args.context_length} batch_size={args.batch_size}")
for name in sizes:
    for mode in modes:
        try:
            mean, std = benchmark(
                **SIZES[name],
                context_length=args.context_length,
                batch_size=args.batch_size,
                mode=mode,
                w=args.w,
                n=args.n,
            )
            print(f"{name:6s} {mode:17s} mean={mean * 1000:9.2f} ms  std={std * 1000:7.2f} ms", flush=True)
        except torch.cuda.OutOfMemoryError:
            print(f"{name:6s} {mode:17s} OOM", flush=True)
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()