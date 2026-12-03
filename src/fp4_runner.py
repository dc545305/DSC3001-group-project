"""Shared FP4 sweep runner for random and selective rounding variants."""

import gc
import tempfile

from src import benchmark_core as benchmark
from src.config import CONFIG


def _decoder_entries(model):
    entries = [
        (f"model.layers.{name}.weight", module.weight)
        for name, module in model.model.layers.named_modules()
        if isinstance(module, benchmark.torch.nn.Linear)
    ]
    weights = benchmark.decoder_linear_weights(model)
    names = [name for name, _ in entries]
    if (
        len(entries) != len(weights)
        or len(set(names)) != len(names)
        or any(weight is not expected for (_, weight), expected in zip(entries, weights))
    ):
        raise RuntimeError("Decoder weight names do not match decoder linear weights.")
    return entries


def _eligible_entries(model, variant, entries):
    layers = model.model.layers
    if not layers:
        raise RuntimeError("The model has no decoder layers.")
    if variant == "exclude_boundary":
        eligible = [
            (name, weight)
            for name, weight in entries
            if not name.startswith("model.layers.0.")
            and not name.startswith(f"model.layers.{len(layers) - 1}.")
        ]
    elif variant == "exclude_projections":
        excluded = {
            f"model.layers.0.self_attn.{projection}.weight"
            for projection in ("q_proj", "k_proj", "v_proj")
        }
        excluded.add(f"model.layers.{len(layers) - 1}.mlp.down_proj.weight")
        names = {name for name, _ in entries}
        missing = excluded - names
        if missing:
            raise RuntimeError(f"Excluded decoder projections are missing: {sorted(missing)}")
        excluded_ids = {id(weight) for name, weight in entries if name in excluded}
        eligible = [(name, weight) for name, weight in entries if name not in excluded]
        if any(id(weight) in excluded_ids for _, weight in eligible):
            raise RuntimeError("Eligible decoder weights share storage with excluded projections.")
    else:
        eligible = entries
    if not eligible:
        raise RuntimeError(f"No decoder weights remain eligible for FP4 variant {variant}.")
    return eligible


def _sweep_percentages():
    sweep = CONFIG["fp4"]["sweep"]
    start = sweep["start_percent"]
    step = sweep["step_percent"]
    end = sweep["end_percent"]
    if not 0 < start <= 100 or not 0 < step <= 100 or not start <= end <= 100:
        raise ValueError("FP4 sweep percentages must be between 1 and 100.")
    values = [start]
    values.extend(percentage for percentage in range(step, end + 1, step) if percentage > start)
    if values[-1] != end:
        values.append(end)
    return values


def _sweep_targets(denominator, eligible_count):
    for percentage in _sweep_percentages():
        target = int(denominator * percentage / 100)
        if target <= 0:
            raise ValueError(f"FP4 sweep target at {percentage}% rounds to zero weights.")
        if target >= eligible_count:
            yield eligible_count / denominator, eligible_count, True
            break
        yield percentage / 100, target, False


def _measure_boolq(fraction, final):
    interval = CONFIG["evaluation"]["boolq"]["interval_percent"]
    if not isinstance(interval, int) or not 1 <= interval <= 100:
        raise ValueError("BoolQ interval_percent must be an integer from 1 through 100.")
    return final or round(fraction * 100) % interval == 0


def _should_profile(fraction, final):
    fp4_config = CONFIG["fp4"]
    selected = any(abs(fraction - value) < 1e-6 for value in fp4_config["profile_fractions"])
    return selected or (final and fp4_config["profile_final"])


def run_fp4_suite(variant):
    if variant not in CONFIG["fp4"]["methods"]:
        raise ValueError(f"Unknown FP4 variant: {variant}")
    selections = CONFIG["fp4"]["methods"][variant]["selections"]
    expected_selections = {
        "random": ["random"],
        "exclude_boundary": ["lowest_error"],
        "exclude_projections": ["lowest_error"],
        "selective": ["lowest_error"],
    }
    if selections != expected_selections.get(variant):
        raise ValueError(
            f"FP4 variant {variant} must use selections "
            f"{expected_selections.get(variant)}."
        )
    tokenizer, eval_ids = benchmark.prepare_benchmark(f"fp4_{variant}")

    benchmark.progress("Loading FP16 model to determine FP4 sweep counts")
    count_model = benchmark.AutoModelForCausalLM.from_pretrained(
        benchmark.MODEL_ID,
        torch_dtype=benchmark.torch.float16,
        device_map="auto",
    )
    all_entries = _decoder_entries(count_model)
    eligible_entries = _eligible_entries(count_model, variant, all_entries)
    eligible_count = sum(weight.numel() for _, weight in eligible_entries)
    if variant == "exclude_projections":
        denominator = sum(parameter.numel() for parameter in count_model.parameters())
    else:
        denominator = sum(weight.numel() for _, weight in all_entries)
    del count_model, all_entries, eligible_entries
    gc.collect()
    benchmark.torch.cuda.empty_cache()
    if not 0 < eligible_count <= denominator:
        raise ValueError("FP4 eligible weight count or denominator is invalid.")
    benchmark.progress(f"Eligible decoder weights: {eligible_count}/{denominator}")

    results = []
    for fraction, target, final in _sweep_targets(denominator, eligible_count):
        measure_boolq = _measure_boolq(fraction, final)
        for selection in selections:
            label = f"FP4 {variant} {fraction:.6f} {selection}"
            if final:
                label += " all eligible"
            model = benchmark.AutoModelForCausalLM.from_pretrained(
                benchmark.MODEL_ID,
                torch_dtype=benchmark.torch.float16,
                device_map="auto",
            )
            entries = _eligible_entries(model, variant, _decoder_entries(model))
            with tempfile.TemporaryDirectory(
                prefix="packed_fp4_", dir=benchmark.OUTPUT_DIR
            ) as directory:
                benchmark.progress(f"{label}: rounding and saving temporary checkpoint")
                selection_metrics = benchmark.simulate_fp4(
                    model,
                    selection,
                    directory,
                    tokenizer,
                    fraction,
                    entries=entries,
                    target_count=target,
                )
                benchmark.progress(f"{label}: reloading and verifying checkpoint")
                restored = benchmark.load_packed_checkpoint(directory)
                benchmark.verify_reloaded_checkpoint(model, restored)
                del model
                gc.collect()
                benchmark.torch.cuda.empty_cache()
                restored.to("cuda:0")
                result = benchmark.evaluate_model(
                    restored,
                    tokenizer,
                    eval_ids,
                    label,
                    measure_boolq=measure_boolq,
                    profile=_should_profile(fraction, final),
                )
                result.update(selection_metrics)
                result["selected_fraction"] = selection_metrics["selected_weights"] / denominator
                result.update(
                    {
                        "fraction": fraction,
                        "fp4_group_size": benchmark.FP4_GROUP_SIZE,
                        "model_disk_size_mib": benchmark.model_disk_size_mib(directory),
                    }
                )
                del restored
                gc.collect()
                benchmark.torch.cuda.empty_cache()
            results.append(result)
            benchmark.progress(f"{label}: temporary checkpoint deleted")
        benchmark.write_results(results, rounding=True)
        if final:
            benchmark.progress(
                f"Completed final fraction {fraction:.6f}: all eligible weights rounded"
            )
        else:
            benchmark.progress(f"Completed fraction {fraction:.2f}")
    benchmark.progress(f"FP4 {variant} sweep complete: {benchmark.OUTPUT_DIR}")
