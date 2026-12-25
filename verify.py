"""Run the CPU checks and all published comparisons without vLLM or CUDA."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def run(*args):
    print("Checking", *args, flush=True)
    subprocess.run([sys.executable, "-B", "-X", "utf8", *args], cwd=ROOT, check=True)


if __name__ == "__main__":
    run("-m", "unittest", "discover", "-s", "native", "-v")
    for name in ("tp2", "mixed512", "stepfit"):
        run(f"experiments/{name}/verify.py")
    run("kernels/decode/verify.py")
    run("kernels/mixed-decode/test_recompute.py")
    run("experiments/capacity/test_capacity.py")
    run("experiments/capacity/capacity.py")
    run("-m", "unittest", "discover", "-s", "experiments/spec_pressure", "-v")
    run("experiments/spec_pressure/verify.py")
    run("experiments/kv_pressure/test_kv.py", "-v")
    run("experiments/kv_pressure/verify.py")
    run("experiments/quantization/gptq/verify.py")
    run("-m", "unittest", "discover", "-s", "experiments/quantization/kvcache", "-v")
    run("experiments/quantization/kvcache/analyze.py")
