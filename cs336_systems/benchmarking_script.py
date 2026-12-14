import statistics
import timeit

import torch
import torch.nn.functional as F

from cs336_basics.model import BasicsTransformerLM

device = "cuda" if torch.cuda.is_available() else "cpu"
 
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
    optimizer = torch.optim.Adam(lm.parameters(), lr=1e-4)
    x = torch.randint(0, vocab_size, (batch_size, context_length), device=device)
    y = torch.randint(0, vocab_size, (batch_size, context_length), device=device)

    def step():
        if mode == "forward":
            with torch.no_grad():
                logits = lm(x)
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

    


