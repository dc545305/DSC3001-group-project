"""Main editable entry point for the complete quantization benchmark pipeline."""

from scripts.baseline_awq_gptq import awq, baseline, gptq
from scripts.fp4_exclude_boundary import main as fp4_exclude_boundary
from scripts.fp4_exclude_projections import main as fp4_exclude_projections
from scripts.fp4_random_rounding import main as fp4_random
from scripts.fp4_selective_rounding import main as fp4_selective


if __name__ == "__main__":
    # Comment out any method call below to skip that test.
    #baseline()
    #awq()
    #gptq()
    #fp4_random()
    fp4_exclude_boundary()
    fp4_exclude_projections()
    #fp4_selective()
