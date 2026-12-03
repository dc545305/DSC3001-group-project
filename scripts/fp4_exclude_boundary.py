"""Run FP4 rounding while excluding the first and last decoder layers."""

from src.fp4_runner import run_fp4_suite


def main():
    run_fp4_suite("exclude_boundary")


if __name__ == "__main__":
    main()
