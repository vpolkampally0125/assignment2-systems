import subprocess
from pathlib import Path

import modal

app = modal.App("cs336-benchmark")

image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.12")
    .apt_install("git", "nsight-systems-2025.3.2")
    .pip_install("uv")
    .run_commands(
        "git clone https://github.com/vpolkampally0125/assignment2-systems /root/repo",
        "cd /root/repo && uv sync",
        force_build=True,  # re-clone on every run so pushed code is picked up; apt/base layers stay cached
    )
    .add_local_file(Path(__file__).parent / "benchmarking_script.py", "/root/repo/cs336_systems/benchmarking_script.py")
    .add_local_file(Path(__file__).parent / "attention_benchmarking.py", "/root/repo/cs336_systems/attention_benchmarking.py")
)


@app.function(image=image, gpu="H100", timeout=3600)
def run(args: list[str]):
    subprocess.run(["uv", "run", "python", "cs336_systems/benchmarking_script.py", *args], cwd="/root/repo", check=True)


@app.function(image=image, gpu="H100", timeout=3600)
def run_attention():
    subprocess.run(["uv", "run", "python", "cs336_systems/attention_benchmarking.py"], cwd="/root/repo", check=True)


@app.function(image=image, gpu="H100", timeout=3600)
def run_code(code: str):
    # Run an arbitrary scratch script (sent as text) inside the repo environment
    Path("/root/repo/_scratch.py").write_text(code)
    subprocess.run(["uv", "run", "python", "_scratch.py"], cwd="/root/repo", check=True)


@app.function(image=image, gpu="H100", timeout=3600)
def memory_snapshot(args: list[str], name: str) -> bytes:
    out = f"/root/{name}.pickle"
    subprocess.run(
        ["uv", "run", "python", "cs336_systems/benchmarking_script.py", *args, "--snapshot", out],
        cwd="/root/repo",
        check=True,
    )
    # The container disappears after the run, so send the file back as bytes
    return Path(out).read_bytes()


@app.function(image=image, gpu="H100")
def check_nsys():
    # check=False so both commands print even if one fails
    subprocess.run(["nsys", "--version"], check=False)
    subprocess.run(["nsys", "status", "-e"], check=False)


@app.function(image=image, gpu="H100", timeout=3600)
def nsys_profile(args: list[str], name: str) -> bytes:
    # Same command shape as the handout: uv run nsys profile [options] -- python script
    out = f"/root/{name}"
    subprocess.run(
        [
            "uv", "run", "nsys", "profile",
            "-o", out,
            "--force-overwrite=true",
            "--trace=cuda,cudnn,cublas,osrt,nvtx",
            "--pytorch=functions-trace,autograd-shapes-nvtx",
            "--",
            "python", "cs336_systems/benchmarking_script.py", *args,
        ],
        cwd="/root/repo",
        check=True,
    )
    # Print text summaries (NVTX ranges, GPU kernels, CUDA API calls) to the terminal.
    # check=False so a stats failure never loses the report file we return below.
    def show_stats(report, keep=None, top=25):
        # One report at a time; trim rows so the thousands of unique aten:: rows don't flood the output
        r = subprocess.run(
            ["nsys", "stats", "--report", report, "--force-export=true", out + ".nsys-rep"],
            cwd="/root/repo", capture_output=True, text=True, check=False,
        )
        lines = r.stdout.splitlines()
        sep = next((i for i, l in enumerate(lines) if l.strip().startswith("--------")), None)
        print(f"\n===== {report} (exit {r.returncode}) =====")
        if sep is None:
            print(r.stdout[-2000:], r.stderr[-2000:])
            return
        rows = lines[sep + 1:]
        rows = [l for l in rows if keep(l)] if keep else rows[:top]
        print("\n".join(lines[sep - 1:sep + 1] + rows))

    show_stats("nvtx_sum", keep=lambda l: any(k in l for k in (":forward", ":transformer block", ":attention", ":feed-forward", ":backward", ":optimizer.step()", ":attn ", "Module.__call__")))
    show_stats("nvtx_gpu_proj_sum", keep=lambda l: any(k in l for k in (":attn ", ":forward", ":transformer block", ":attention", ":feed-forward")))
    show_stats("cuda_gpu_kern_sum")
    show_stats("cuda_api_sum", top=12)
    # The container disappears after the run, so send the report file back as bytes
    return Path(out + ".nsys-rep").read_bytes()


@app.local_entrypoint()
def main(size: str = "all", mode: str = "all", w: int = 5, n: int = 10, context_length: int = 512, precision: str = "fp32", compile: bool = False, compile_optimizer: bool = False):
    run.remote([
        "--size", size, "--mode", mode, "--w", str(w), "--n", str(n),
        "--context_length", str(context_length), "--precision", precision,
        *(["--compile"] if compile else []),
        *(["--compile_optimizer"] if compile_optimizer else []),
    ])


@app.local_entrypoint()
def check():
    check_nsys.remote()


@app.local_entrypoint()
def profile(size: str = "small", mode: str = "forward", w: int = 5, n: int = 10, context_length: int = 512, precision: str = "fp32"):
    # Profile ONE config (not "all"), so the report only contains that run
    name = f"{size}_{mode}_ctx{context_length}_{precision}"
    data = nsys_profile.remote(
        ["--size", size, "--mode", mode, "--w", str(w), "--n", str(n), "--context_length", str(context_length), "--precision", precision],
        name,
    )
    path = Path(f"{name}.nsys-rep")
    path.write_bytes(data)
    print(f"Saved {path} ({len(data) / 1e6:.1f} MB). Open it in the Nsight Systems desktop app.")


@app.local_entrypoint()
def memory(size: str = "small", mode: str = "forward", w: int = 3, n: int = 2, context_length: int = 512, precision: str = "fp32"):
    # n >= 2 is needed for the std in the timing line; the snapshot is one extra step after the timed ones
    name = f"mem_{size}_{mode}_ctx{context_length}_{precision}"
    data = memory_snapshot.remote(
        ["--size", size, "--mode", mode, "--w", str(w), "--n", str(n), "--context_length", str(context_length), "--precision", precision],
        name,
    )
    path = Path(f"{name}.pickle")
    path.write_bytes(data)
    print(f"Saved {path} ({len(data) / 1e6:.1f} MB). Load it at https://pytorch.org/memory_viz")


@app.local_entrypoint()
def attention():
    run_attention.remote()


@app.local_entrypoint()
def scratch(path: str):
    run_code.remote(Path(path).read_text())
