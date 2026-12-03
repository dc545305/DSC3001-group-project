"""Entry points for the FP16 baseline, AWQ, and GPTQ benchmarks."""

from src.benchmark_core import run_awq, run_baseline, run_gptq


def baseline():
    run_baseline()


def awq():
    run_awq()


def gptq():
    run_gptq()


if __name__ == "__main__":
    baseline()
    awq()
    gptq()
