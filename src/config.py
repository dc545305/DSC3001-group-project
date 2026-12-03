"""Load and validate benchmark settings from the project's YAML configuration."""

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config" / "benchmark.yaml"


def _require_integer(value: Any, name: str, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer greater than or equal to {minimum}.")


def load_config() -> dict[str, Any]:
    with CONFIG_PATH.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError(f"Expected a YAML mapping in {CONFIG_PATH}.")
    generation = config["generation"]
    _require_integer(generation["repetitions"], "generation.repetitions", 1)
    _require_integer(generation["warmup_repetitions"], "generation.warmup_repetitions", 0)
    _require_integer(generation["max_new_tokens"], "generation.max_new_tokens", 1)
    if not isinstance(generation["prompts"], dict) or not generation["prompts"]:
        raise ValueError("generation.prompts must be a non-empty mapping.")

    interval = config["evaluation"]["boolq"]["interval_percent"]
    _require_integer(interval, "evaluation.boolq.interval_percent", 1)
    if interval > 100:
        raise ValueError("evaluation.boolq.interval_percent must not exceed 100.")
    _require_integer(config["evaluation"]["wikitext2"]["token_limit"], "evaluation.wikitext2.token_limit", 2)
    _require_integer(
        config["evaluation"]["wikitext2"]["perplexity_window_size"],
        "evaluation.wikitext2.perplexity_window_size",
        2,
    )

    fp4 = config["fp4"]
    _require_integer(fp4["group_size"], "fp4.group_size", 1)
    _require_integer(fp4["chunk_size"], "fp4.chunk_size", 1)
    if fp4["chunk_size"] % fp4["group_size"]:
        raise ValueError("fp4.chunk_size must be a multiple of fp4.group_size.")
    sweep = fp4["sweep"]
    for key in ("start_percent", "step_percent", "end_percent"):
        _require_integer(sweep[key], f"fp4.sweep.{key}", 1)
        if sweep[key] > 100:
            raise ValueError(f"fp4.sweep.{key} must not exceed 100.")
    if sweep["start_percent"] > sweep["end_percent"]:
        raise ValueError("fp4.sweep.start_percent must not exceed end_percent.")
    if not isinstance(fp4["profile_fractions"], list) or any(
        isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= 1
        for value in fp4["profile_fractions"]
    ):
        raise ValueError("fp4.profile_fractions must contain decimal fractions in (0, 1].")
    _require_integer(config["profiler"]["top_operators"], "profiler.top_operators", 1)
    if not isinstance(config["profiler"]["enabled"], bool):
        raise ValueError("profiler.enabled must be a boolean.")
    if not isinstance(config["fp4"]["profile_final"], bool):
        raise ValueError("fp4.profile_final must be a boolean.")
    return config


CONFIG = load_config()
