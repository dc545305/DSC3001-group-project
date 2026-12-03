"""Run FP4 rounding while excluding selected decoder projections."""

from src.fp4_runner import run_fp4_suite


def main():
    run_fp4_suite("exclude_projections")


if __name__ == "__main__":
    main()
