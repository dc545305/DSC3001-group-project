"""Shared model, evaluation, quantization, and result-writing helpers."""

import contextlib
import csv
import gc
import json
import logging
import math
import os
import re
import subprocess
import tempfile
import threading
import time
import warnings
from pathlib import Path

from src.config import CONFIG, PROJECT_ROOT

os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["HF_DATASETS_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ["HF_HUB_VERBOSITY"] = "error"
os.environ["TQDM_DISABLE"] = "1"
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)

print("Loading benchmark dependencies...", flush=True)
with open(os.devnull, "w") as quiet, contextlib.redirect_stdout(quiet):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from auto_gptq import AutoGPTQForCausalLM, BaseQuantizeConfig
    from awq import AutoAWQForCausalLM
    from datasets import load_dataset
    from safetensors.torch import load_file, save_file
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, GenerationConfig

MODEL_ID = CONFIG["model"]["id"]
PROMPTS = CONFIG["generation"]["prompts"]
REPETITIONS = CONFIG["generation"]["repetitions"]
MAX_NEW_TOKENS = CONFIG["generation"]["max_new_tokens"]
FP4_GROUP_SIZE = CONFIG["fp4"]["group_size"]
FP4_CHUNK_SIZE = CONFIG["fp4"]["chunk_size"]
RANDOM_SEED = CONFIG["fp4"]["random_seed"]
BOOLQ_DATASET = None
OUTPUT_DIR = ""
GPU_SMI_ID = "0"


def progress(message):
    print(message, flush=True)


def model_disk_size_mib(directory):
    total_bytes = 0
    has_weights = False
    for root, _, files in os.walk(directory):
        for name in files:
            path = os.path.join(root, name)
            total_bytes += os.path.getsize(path)
            if name.endswith((".safetensors", ".bin")):
                has_weights = True
    if not has_weights:
        raise RuntimeError(f"No model weight files found in {directory}")
    return total_bytes / (1024 ** 2)


def measure_fp16_disk_size(model, tokenizer):
    with tempfile.TemporaryDirectory(prefix="qwen_fp16_storage_", dir=OUTPUT_DIR) as directory:
        model.save_pretrained(directory, safe_serialization=True)
        tokenizer.save_pretrained(directory)
        return model_disk_size_mib(directory)


def _sample_gpu(
    stop_event,
    samples,
    errors,
    interval_seconds=CONFIG["telemetry"]["gpu_sample_interval_seconds"],
):
    command = [
        "nvidia-smi",
        f"--id={GPU_SMI_ID}",
        "--query-gpu=utilization.gpu,memory.used",
        "--format=csv,noheader,nounits",
    ]
    try:
        while not stop_event.is_set():
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                check=True,
                timeout=CONFIG["telemetry"]["nvidia_smi_timeout_seconds"],
            )
            utilization, memory_used = (int(value.strip()) for value in result.stdout.strip().split(","))
            samples.append({"utilization_percent": utilization, "memory_mib": memory_used})
            stop_event.wait(interval_seconds)
    except Exception as exc:
        errors.append(exc)
        stop_event.set()


def measure_generation(model, tokenizer, label, prompt, sample_gpu=False):
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {name: tensor.to("cuda:0") for name, tensor in inputs.items()}
    inner_model = getattr(getattr(model, "model", None), "model", None)
    if hasattr(inner_model, "last_forward_num_tokens"):
        inner_model.last_forward_num_tokens = 0

    samples, sampling_errors = [], []
    stop_event = threading.Event()
    sampler = None
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    if sample_gpu:
        sampler = threading.Thread(target=_sample_gpu, args=(stop_event, samples, sampling_errors), daemon=True)
        sampler.start()
    start_time = time.perf_counter()
    try:
        with torch.inference_mode():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=CONFIG["generation"]["do_sample"],
                use_cache=CONFIG["generation"]["use_cache"],
                pad_token_id=tokenizer.pad_token_id,
            )
        torch.cuda.synchronize()
        elapsed_seconds = time.perf_counter() - start_time
    finally:
        if sampler is not None:
            stop_event.set()
            sampler.join()
    if sampling_errors:
        raise RuntimeError(f"GPU sampling failed for {label}.") from sampling_errors[0]
    if sample_gpu and not samples:
        raise RuntimeError(f"nvidia-smi returned no GPU samples for {label}.")

    generated_ids = output_ids[0, inputs["input_ids"].shape[1]:]
    generated_tokens = generated_ids.numel()
    metrics = {
        "label": label,
        "reply": tokenizer.decode(generated_ids, skip_special_tokens=True),
        "latency_seconds": elapsed_seconds,
        "generated_tokens": generated_tokens,
        "tokens_per_second": generated_tokens / elapsed_seconds,
        "peak_cuda_allocated_mib": torch.cuda.max_memory_allocated() / (1024 ** 2),
        "peak_cuda_reserved_mib": torch.cuda.max_memory_reserved() / (1024 ** 2),
    }
    if sample_gpu:
        metrics.update({
            "gpu_utilization_avg_percent": sum(s["utilization_percent"] for s in samples) / len(samples),
            "gpu_utilization_max_percent": max(s["utilization_percent"] for s in samples),
            "nvidia_smi_memory_avg_mib": sum(s["memory_mib"] for s in samples) / len(samples),
            "nvidia_smi_memory_max_mib": max(s["memory_mib"] for s in samples),
        })
    return metrics


def benchmark_generation(model, tokenizer, label):
    if REPETITIONS < 1:
        raise ValueError("REPETITIONS must be at least one.")
    progress(f"{label}: warming up {len(PROMPTS)} prompts")
    for prompt in PROMPTS.values():
        for _ in range(CONFIG["generation"]["warmup_repetitions"]):
            measure_generation(model, tokenizer, label, prompt)

    runs = []
    for repetition in range(REPETITIONS):
        progress(f"{label}: timed repetition {repetition + 1}/{REPETITIONS}")
        for prompt_name, prompt in PROMPTS.items():
            run = measure_generation(model, tokenizer, label, prompt)
            run.update({"prompt_name": prompt_name, "repetition": repetition + 1})
            runs.append(run)
    progress(f"{label}: collecting GPU telemetry")
    telemetry = [measure_generation(model, tokenizer, label, prompt, sample_gpu=True)
                 for prompt in PROMPTS.values()]

    result = {"label": label, "run_count": len(runs), "runs": runs}
    for metric in ("latency_seconds", "tokens_per_second", "generated_tokens",
                   "peak_cuda_allocated_mib", "peak_cuda_reserved_mib"):
        values = [run[metric] for run in runs]
        result[f"{metric}_avg"] = sum(values) / len(values)
        result[f"{metric}_max"] = max(values)
    for prefix in ("gpu_utilization", "nvidia_smi_memory"):
        unit = "percent" if prefix == "gpu_utilization" else "mib"
        avg_key = f"{prefix}_avg_{unit}"
        max_key = f"{prefix}_max_{unit}"
        result[avg_key] = sum(run[avg_key] for run in telemetry) / len(telemetry)
        result[max_key] = max(run[max_key] for run in telemetry)
    return result


def profile_generation(model, tokenizer, label):
    """Capture a separate fixed-prompt CPU/CUDA profile without timing runs."""
    if not CONFIG["profiler"]["enabled"]:
        return {}
    prompt_name = CONFIG["profiler"]["prompt_name"]
    if prompt_name not in PROMPTS:
        raise ValueError(f"Unknown profiler prompt name: {prompt_name}")
    profiler_dir = os.path.join(OUTPUT_DIR, "profiler")
    os.makedirs(profiler_dir, exist_ok=True)
    safe_label = re.sub(r"[^A-Za-z0-9_.-]+", "_", label).strip("_")
    trace_path = os.path.join(profiler_dir, f"{safe_label}.trace.json")
    summary_path = os.path.join(profiler_dir, f"{safe_label}.summary.txt")
    inputs = tokenizer(PROMPTS[prompt_name], return_tensors="pt")
    inputs = {name: tensor.to("cuda:0") for name, tensor in inputs.items()}
    activities = [
        torch.profiler.ProfilerActivity.CPU,
        torch.profiler.ProfilerActivity.CUDA,
    ]
    with torch.profiler.profile(
        activities=activities,
        record_shapes=CONFIG["profiler"]["record_shapes"],
        profile_memory=CONFIG["profiler"]["profile_memory"],
        with_stack=CONFIG["profiler"]["with_stack"],
    ) as profiler:
        with torch.inference_mode():
            model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=CONFIG["generation"]["do_sample"],
                use_cache=CONFIG["generation"]["use_cache"],
                pad_token_id=tokenizer.pad_token_id,
            )
        torch.cuda.synchronize()
    profiler.export_chrome_trace(trace_path)
    limit = CONFIG["profiler"]["top_operators"]
    cpu_table = profiler.key_averages().table(sort_by="cpu_time_total", row_limit=limit)
    cuda_table = profiler.key_averages().table(sort_by="cuda_time_total", row_limit=limit)
    with open(summary_path, "w", encoding="utf-8") as file:
        file.write(f"Profile: {label}\n")
        file.write(f"Prompt: {prompt_name}\n\n")
        file.write("Top operators by CUDA time:\n")
        file.write(cuda_table)
        file.write("\n\nTop operators by CPU time:\n")
        file.write(cpu_table)
        file.write("\n")
    progress(f"{label}: profiler trace and summary saved")
    return {
        "profile_trace": os.path.relpath(trace_path, OUTPUT_DIR),
        "profile_summary": os.path.relpath(summary_path, OUTPUT_DIR),
    }


def evaluate_model(model, tokenizer, eval_ids, label, measure_boolq=True, disk_size=None, profile=False):
    """Apply the shared generation, WikiText-2, BoolQ, telemetry, and profile procedure."""
    result = benchmark_generation(model, tokenizer, label)
    progress(f"{label}: measuring WikiText-2 perplexity")
    result["perplexity_wikitext2_test"] = measure_perplexity(model, eval_ids)
    if measure_boolq:
        progress(f"{label}: measuring BoolQ accuracy")
        result.update(measure_boolq_accuracy(model, tokenizer))
    if disk_size is not None:
        result["model_disk_size_mib"] = disk_size
    if profile:
        result.update(profile_generation(model, tokenizer, label))
    return result


@torch.inference_mode()
def measure_boolq_accuracy(model, tokenizer):
    global BOOLQ_DATASET
    if BOOLQ_DATASET is None:
        progress("Loading BoolQ validation data")
        boolq_config = CONFIG["evaluation"]["boolq"]
        BOOLQ_DATASET = load_dataset(boolq_config["dataset"], split=boolq_config["split"])

    correct = 0
    unparseable = 0
    total = len(BOOLQ_DATASET)
    if total == 0:
        raise RuntimeError("BoolQ validation split is empty.")

    for index, example in enumerate(BOOLQ_DATASET):
        answer = example["answer"]
        if not isinstance(answer, bool):
            raise TypeError(f"BoolQ answer at index {index} is not boolean.")
        prompt = (
            "Answer the question using the passage. Reply with only Yes or No.\n\n"
            f"Passage: {example['passage']}\n"
            f"Question: {example['question']}"
        )
        input_ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        ).to("cuda:0")
        output_ids = model.generate(
            input_ids=input_ids,
            max_new_tokens=CONFIG["evaluation"]["boolq"]["max_new_tokens"],
            do_sample=CONFIG["generation"]["do_sample"],
            use_cache=CONFIG["generation"]["use_cache"],
            pad_token_id=tokenizer.pad_token_id,
        )
        generated_ids = output_ids[0, input_ids.shape[1]:]
        prediction = re.search(
            r"\b(yes|no)\b",
            tokenizer.decode(generated_ids, skip_special_tokens=True),
            flags=re.IGNORECASE,
        )
        if prediction is None:
            unparseable += 1
        elif (prediction.group(1).lower() == "yes") == answer:
            correct += 1
        if (index + 1) % 100 == 0 or index + 1 == total:
            progress(f"BoolQ validation: {index + 1}/{total}")

    return {
        "boolq_accuracy_percent": 100 * correct / total,
        "boolq_correct": correct,
        "boolq_total": total,
        "boolq_unparseable": unparseable,
    }


def pack_fp4_chunk(file, original, rounded, indices, scales, mask, group_size):
    original = original.detach().cpu().numpy()
    rounded = rounded.detach().cpu().numpy()
    indices = indices.detach().cpu().numpy().astype(np.uint8)
    scales = scales.detach().cpu().numpy().astype("<f4")
    mask = mask.detach().cpu().numpy().astype(np.bool_)
    codes = indices[mask] | (np.signbit(rounded[mask]).astype(np.uint8) << 3)
    packed_codes = np.zeros((len(codes) + 1) // 2, dtype=np.uint8)
    packed_codes[:] = codes[::2]
    packed_codes[:len(codes) // 2] |= codes[1::2] << 4
    offset = file.tell()
    file.write(np.packbits(mask, bitorder="little").tobytes())
    file.write(packed_codes.tobytes())
    file.write(original[~mask].astype("<f2").tobytes())
    file.write(scales.tobytes())
    return {"offset": offset, "count": len(mask), "selected": int(mask.sum())}


def unpack_fp4_chunk(file, record, group_size):
    count, selected = record["count"], record["selected"]
    if count <= 0 or not 0 <= selected <= count or group_size <= 0:
        raise ValueError("Invalid packed FP4 chunk metadata.")
    def read_exact(size):
        data = file.read(size)
        if len(data) != size:
            raise ValueError("Truncated packed FP4 checkpoint.")
        return data
    file.seek(record["offset"])
    mask = np.unpackbits(np.frombuffer(read_exact((count + 7) // 8), dtype=np.uint8),
                         bitorder="little")[:count].astype(np.bool_)
    if int(mask.sum()) != selected:
        raise ValueError("Packed FP4 mask count does not match metadata.")
    packed = np.frombuffer(read_exact((selected + 1) // 2), dtype=np.uint8)
    codes = np.empty(selected, dtype=np.uint8)
    codes[::2] = packed & 15
    codes[1::2] = packed[:selected // 2] >> 4
    unselected = np.frombuffer(read_exact((count - selected) * 2), dtype="<f2")
    scales = np.frombuffer(read_exact(((count + group_size - 1) // group_size) * 4), dtype="<f4")
    levels = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=np.float32)
    values = levels[codes & 7] * scales[np.flatnonzero(mask) // group_size]
    values = np.copysign(values, np.where(codes & 8, -1.0, 1.0)).astype(np.float16)
    result = np.empty(count, dtype=np.float16)
    result[mask] = values
    result[~mask] = unselected
    return result


def save_packed_checkpoint(model, tokenizer, directory, names, records):
    state = model.state_dict()
    missing = set(names) - set(state)
    if missing:
        raise RuntimeError(f"Decoder weights missing from state_dict: {sorted(missing)}")
    packed_names = set(names)
    other, aliases, stored = {}, {}, {}
    for name, value in state.items():
        if name in packed_names:
            continue
        key = (value.device, value.dtype, value.data_ptr(), tuple(value.shape), tuple(value.stride()))
        if value.numel() and key in stored:
            aliases[name] = stored[key]
        else:
            other[name] = value.detach().cpu().contiguous().clone()
            if value.numel():
                stored[key] = name
    save_file(other, os.path.join(directory, "other_weights.safetensors"))
    model.config.save_pretrained(directory)
    if model.generation_config is not None:
        model.generation_config.save_pretrained(directory)
    tokenizer.save_pretrained(directory)
    manifest = {"format": "mixed-fp4-v1", "group_size": FP4_GROUP_SIZE,
                "records": records, "aliases": aliases}
    with open(os.path.join(directory, "fp4_manifest.json"), "w", encoding="utf-8") as file:
        json.dump(manifest, file)


def load_packed_checkpoint(directory):
    with open(os.path.join(directory, "fp4_manifest.json"), encoding="utf-8") as file:
        manifest = json.load(file)
    if manifest["format"] != "mixed-fp4-v1":
        raise ValueError("Unsupported packed FP4 checkpoint format.")
    config = AutoConfig.from_pretrained(directory, local_files_only=True)
    model = AutoModelForCausalLM.from_config(config, torch_dtype=torch.float16)
    state = load_file(os.path.join(directory, "other_weights.safetensors"), device="cpu")
    expected = model.state_dict()
    for name, source in manifest.get("aliases", {}).items():
        if name in state or name not in expected or source not in state:
            raise ValueError(f"Invalid shared-tensor alias: {name} -> {source}")
        if expected[name].shape != state[source].shape or expected[name].dtype != state[source].dtype:
            raise ValueError(f"Shared-tensor metadata differs: {name} -> {source}")
        state[name] = state[source]
    offsets = {}
    with open(os.path.join(directory, "fp4_weights.bin"), "rb") as file:
        for record in manifest["records"]:
            name, shape = record["name"], record["shape"]
            if name not in expected or list(expected[name].shape) != shape:
                raise ValueError(f"Invalid FP4 tensor metadata for {name}.")
            if name not in offsets:
                if name in state:
                    raise ValueError(f"Duplicate FP4 tensor {name}.")
                state[name] = torch.empty(shape, dtype=torch.float16)
                offsets[name] = 0
            end = record["start"] + record["count"]
            if record["start"] != offsets[name] or end > state[name].numel():
                raise ValueError(f"Invalid FP4 chunk range for {name}.")
            values = unpack_fp4_chunk(file, record, manifest["group_size"])
            state[name].view(-1)[record["start"]:end].copy_(torch.from_numpy(values))
            offsets[name] = end
    if any(offsets[name] != state[name].numel() for name in offsets):
        raise ValueError("Incomplete packed FP4 tensor.")
    model.load_state_dict(state, strict=True)
    generation_path = os.path.join(directory, "generation_config.json")
    if os.path.exists(generation_path):
        model.generation_config = GenerationConfig.from_pretrained(directory, local_files_only=True)
    model.eval()
    return model


def verify_reloaded_checkpoint(original, reloaded):
    original_state, reloaded_state = original.state_dict(), reloaded.state_dict()
    if original_state.keys() != reloaded_state.keys():
        raise RuntimeError("Reloaded checkpoint has different tensor names.")
    for name, value in original_state.items():
        expected = value.detach().cpu().contiguous()
        actual = reloaded_state[name].detach().cpu().contiguous()
        if expected.dtype != actual.dtype or expected.shape != actual.shape:
            raise RuntimeError(f"Reloaded tensor metadata differs: {name}")
        if expected.dtype == torch.float16:
            expected, actual = expected.view(torch.int16), actual.view(torch.int16)
        if not torch.equal(expected, actual):
            raise RuntimeError(f"Reloaded tensor differs: {name}")


@torch.inference_mode()
def measure_perplexity(model, input_ids):
    total_nll = 0.0
    total_tokens = 0
    window_size = CONFIG["evaluation"]["wikitext2"]["perplexity_window_size"]
    for start in range(0, input_ids.shape[1], window_size):
        window = input_ids[:, start:start + window_size].to("cuda:0")
        if window.shape[1] < 2:
            continue
        logits = model(input_ids=window, use_cache=False).logits
        loss = F.cross_entropy(
            logits[:, :-1, :].float().reshape(-1, logits.shape[-1]),
            window[:, 1:].reshape(-1),
            reduction="sum",
        )
        total_nll += loss.item()
        total_tokens += window.shape[1] - 1
    if total_tokens == 0:
        raise ValueError("Perplexity evaluation needs at least two tokens in a window.")
    return math.exp(total_nll / total_tokens)


def decoder_linear_weights(model):
    weights = [module.weight for module in model.model.layers.modules()
               if isinstance(module, torch.nn.Linear)]
    if not weights or any(weight.dtype != torch.float16 or weight.device.type != "cuda" for weight in weights):
        raise RuntimeError("Expected FP16 decoder linear weights on the CUDA GPU.")
    return weights


def weight_chunks(weights):
    for weight in weights:
        flat = weight.view(-1)
        for start in range(0, flat.numel(), FP4_CHUNK_SIZE):
            yield flat[start:start + FP4_CHUNK_SIZE]


def fp4_round(values, return_details=False):
    original_count = values.numel()
    padding = (-original_count) % FP4_GROUP_SIZE
    grouped = F.pad(values.float(), (0, padding)).view(-1, FP4_GROUP_SIZE)
    scales = grouped.abs().amax(dim=1, keepdim=True) / 6.0
    scales = torch.where(scales == 0, torch.ones_like(scales), scales)
    levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=values.device)
    midpoints = (levels[:-1] + levels[1:]) / 2
    indices = torch.bucketize((grouped.abs() / scales).contiguous(), midpoints)
    rounded = (grouped.sign() * levels[indices] * scales).reshape(-1)[:original_count].to(torch.float16)
    errors = (values.float() - rounded.float()).abs()
    if return_details:
        return rounded, errors, indices.reshape(-1)[:original_count], scales.reshape(-1)
    return rounded, errors


def selected_weight_count(total, fraction):
    if not 0 < fraction <= 1:
        raise ValueError("The FP4 fraction must be greater than zero and at most one.")
    target = int(total * fraction)
    if not 0 < target <= total:
        raise ValueError("The selected weight count must be between one and the total.")
    return target


@torch.inference_mode()
def random_rounding_mask(numel, remaining, to_select, rng, generator, device):
    """Choose an exact-size uniform subset for one FP4 chunk."""
    take = to_select if numel == remaining else int(
        rng.hypergeometric(to_select, remaining - to_select, numel)
    )
    mask = torch.zeros(numel, dtype=torch.bool, device=device)
    mask[torch.randperm(numel, device=device, generator=generator)[:take]] = True
    return mask, remaining - numel, to_select - take


@torch.no_grad()
def simulate_fp4(model, selection, directory, tokenizer, fraction, entries=None, target_count=None):
    if selection not in ("lowest_error", "random"):
        raise ValueError(f"Unknown selection method: {selection}")
    if FP4_CHUNK_SIZE % FP4_GROUP_SIZE != 0:
        raise ValueError("FP4_CHUNK_SIZE must be a multiple of FP4_GROUP_SIZE.")
    if entries is None:
        weights = decoder_linear_weights(model)
        names = [f"model.layers.{name}.weight" for name, module in model.model.layers.named_modules()
                 if isinstance(module, torch.nn.Linear)]
        entries = list(zip(names, weights))
    else:
        names, weights = zip(*entries)
        names, weights = list(names), list(weights)
    if len(names) != len(weights) or len(set(names)) != len(names):
        raise RuntimeError("Decoder weight names do not match selected weights.")
    total = sum(weight.numel() for weight in weights)
    target = selected_weight_count(total, fraction) if target_count is None else target_count
    if not 0 < target <= total:
        raise ValueError("The FP4 target must be between one and the eligible weight count.")
    parameter_bytes = sum(parameter.numel() * parameter.element_size() for parameter in model.parameters())
    group_count = sum((weight.numel() + FP4_GROUP_SIZE - 1) // FP4_GROUP_SIZE for weight in weights)
    torch.cuda.synchronize()
    started = time.perf_counter()

    threshold = None
    ties_remaining = 0
    if selection == "lowest_error":
        all_errors = torch.empty(total, device="cuda:0", dtype=torch.float32)
        offset = 0
        for chunk in weight_chunks(weights):
            _, errors = fp4_round(chunk)
            all_errors[offset:offset + chunk.numel()].copy_(errors)
            offset += chunk.numel()
        threshold = torch.kthvalue(all_errors, target).values.item()
        less_count = 0
        for start in range(0, total, FP4_CHUNK_SIZE):
            less_count += (all_errors[start:start + FP4_CHUNK_SIZE] < threshold).sum().item()
        ties_remaining = target - less_count
        del all_errors
        torch.cuda.empty_cache()

    rng = np.random.default_rng(RANDOM_SEED)
    generator = torch.Generator(device="cuda:0").manual_seed(RANDOM_SEED)
    remaining, to_select = total, target
    selected_count = 0
    error_sum = 0.0
    packing_seconds = 0.0
    packed_records = []
    packed_path = os.path.join(directory, "fp4_weights.bin")
    packed_file = open(packed_path, "wb")
    try:
        chunks = ((name, weight, start, weight.view(-1)[start:start + FP4_CHUNK_SIZE])
                  for name, weight in zip(names, weights)
                  for start in range(0, weight.numel(), FP4_CHUNK_SIZE))
        for name, weight, start, chunk in chunks:
            rounded, errors, indices, scales = fp4_round(chunk, return_details=True)
            if selection == "lowest_error":
                mask = errors < threshold
                if ties_remaining:
                    tied = errors == threshold
                    tie_ranks = tied.cumsum(dim=0)
                    mask |= tied & (tie_ranks <= ties_remaining)
                    ties_remaining -= min(ties_remaining, tied.sum().item())
            else:
                mask, remaining, to_select = random_rounding_mask(
                    chunk.numel(), remaining, to_select, rng, generator, chunk.device
                )
            count = mask.sum().item()
            selected_count += count
            error_sum += errors.masked_select(mask).sum(dtype=torch.float64).item()
            torch.cuda.synchronize()
            packing_started = time.perf_counter()
            record = pack_fp4_chunk(
                packed_file, chunk, rounded, indices, scales, mask, FP4_GROUP_SIZE,
            )
            record.update({"name": name, "shape": list(weight.shape), "start": start})
            packed_records.append(record)
            packing_seconds += time.perf_counter() - packing_started
            chunk.copy_(torch.where(mask, rounded, chunk))
    finally:
        packed_file.close()
    if selected_count != target or (selection == "lowest_error" and ties_remaining):
        raise RuntimeError(f"Expected {target} selected weights, got {selected_count}.")
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started - packing_seconds
    save_packed_checkpoint(model, tokenizer, directory, names, packed_records)
    estimated_bits = 4 * target + 16 * (total - target) + total + 32 * group_count
    estimated_bytes = parameter_bytes - 2 * total + estimated_bits / 8
    return {
        "selection": selection,
        "eligible_weights": total,
        "selected_weights": selected_count,
        "selected_fraction": selected_count / total,
        "selected_mean_abs_weight_error": error_sum / selected_count,
        "estimated_packed_parameter_mib": estimated_bytes / (1024 ** 2),
        "selection_seconds": elapsed,
        "error_threshold": threshold,
    }

def prepare_benchmark(run_name):
    global REPETITIONS, OUTPUT_DIR, GPU_SMI_ID
    progress("Checking CUDA configuration")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use an NVIDIA GPU instance with a compatible driver and CUDA-enabled PyTorch.")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one GPU with CUDA_VISIBLE_DEVICES so inference and telemetry use the same device.")
    visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    GPU_SMI_ID = visible_devices.split(",")[0].strip() if visible_devices else "0"
    if GPU_SMI_ID.startswith("MIG-"):
        raise RuntimeError("MIG GPU telemetry is not supported by this benchmark.")
    REPETITIONS = CONFIG["generation"]["repetitions"]
    output_parent = Path(CONFIG["output"]["directory"])
    if not output_parent.is_absolute():
        output_parent = PROJECT_ROOT / output_parent
    output_parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR = tempfile.mkdtemp(prefix=f"{run_name}_", dir=str(output_parent.resolve()))
    progress(f"Output directory: {OUTPUT_DIR}")
    progress("Loading tokenizer and WikiText-2 evaluation data")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    wikitext = CONFIG["evaluation"]["wikitext2"]
    eval_dataset = load_dataset(wikitext["dataset"], wikitext["config"], split=wikitext["split"])
    eval_text = "\n\n".join(eval_dataset["text"])
    eval_ids = tokenizer(
        eval_text, return_tensors="pt", truncation=True, max_length=wikitext["token_limit"],
    )["input_ids"]
    if eval_ids.shape[1] != wikitext["token_limit"]:
        raise RuntimeError(
            f"WikiText-2 test split yielded fewer than {wikitext['token_limit']} tokens."
        )
    del eval_dataset, eval_text
    return tokenizer, eval_ids


def run_baseline():
    tokenizer, eval_ids = prepare_benchmark("baseline")
    progress("Loading baseline FP16 model")
    baseline_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    metrics = evaluate_model(
        baseline_model,
        tokenizer,
        eval_ids,
        "Baseline FP16",
        disk_size=measure_fp16_disk_size(baseline_model, tokenizer),
        profile=True,
    )
    write_results([metrics])
    del baseline_model
    gc.collect()
    torch.cuda.empty_cache()
    progress("Baseline FP16 benchmark complete")


def run_awq():
    tokenizer, eval_ids = prepare_benchmark("awq")
    quant_config = {
        key: CONFIG["awq"][key]
        for key in ("zero_point", "q_group_size", "w_bit", "version")
    }
    progress("Loading and quantizing AWQ model")
    awq_model = AutoAWQForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    torch.cuda.synchronize()
    quantization_start = time.perf_counter()
    awq_model.quantize(tokenizer, quant_config=quant_config)
    torch.cuda.synchronize()
    awq_quantization_seconds = time.perf_counter() - quantization_start
    with tempfile.TemporaryDirectory(prefix="awq_", dir=OUTPUT_DIR) as directory:
        progress("Saving AWQ checkpoint")
        awq_model.save_quantized(directory)
        tokenizer.save_pretrained(directory)
        disk_size = model_disk_size_mib(directory)
        del awq_model
        gc.collect()
        torch.cuda.empty_cache()
        quantized_model = AutoAWQForCausalLM.from_quantized(
            directory,
            device_map="auto",
            fuse_layers=CONFIG["awq"]["fuse_layers"],
        )
        metrics = evaluate_model(
            quantized_model, tokenizer, eval_ids, "AWQ 4-bit", disk_size=disk_size
        )
        del quantized_model
        gc.collect()
        torch.cuda.empty_cache()
    metrics["quantization_seconds"] = awq_quantization_seconds
    write_results([metrics])
    progress("AWQ benchmark complete")


def _load_gptq_calibration_data(tokenizer):
    config = CONFIG["gptq"]
    progress("Loading GPTQ calibration data")
    dataset = load_dataset(
        config["calibration_dataset"],
        config["calibration_config"],
        split=config["calibration_split"],
        streaming=True,
    )
    calibration_data = []
    for example in dataset:
        if not example["text"].strip():
            continue
        encoded = tokenizer(example["text"], truncation=True, max_length=config["passage_max_tokens"])
        if len(encoded["input_ids"]) < config["min_passage_tokens"]:
            continue
        calibration_data.append(
            {"input_ids": encoded["input_ids"], "attention_mask": encoded["attention_mask"]}
        )
        if len(calibration_data) == config["calibration_passages"]:
            break
    if len(calibration_data) != config["calibration_passages"]:
        raise RuntimeError(
            f"Expected {config['calibration_passages']} GPTQ calibration passages, "
            f"found {len(calibration_data)}."
        )
    return calibration_data, dataset


def run_gptq():
    tokenizer, eval_ids = prepare_benchmark("gptq")
    config = CONFIG["gptq"]
    quant_config = BaseQuantizeConfig(
        bits=config["bits"],
        group_size=config["group_size"],
        desc_act=config["desc_act"],
    )
    calibration_data, dataset = _load_gptq_calibration_data(tokenizer)
    progress("Loading and quantizing GPTQ model")
    gptq_model = AutoGPTQForCausalLM.from_pretrained(MODEL_ID, quant_config)
    torch.cuda.synchronize()
    quantization_start = time.perf_counter()
    gptq_model.quantize(calibration_data, cache_examples_on_gpu=config["cache_examples_on_gpu"])
    torch.cuda.synchronize()
    quantization_seconds = time.perf_counter() - quantization_start
    with tempfile.TemporaryDirectory(prefix="gptq_", dir=OUTPUT_DIR) as directory:
        progress("Saving GPTQ checkpoint")
        gptq_model.save_quantized(directory, use_safetensors=config["use_safetensors"])
        tokenizer.save_pretrained(directory)
        disk_size = model_disk_size_mib(directory)
        del gptq_model, calibration_data, dataset
        gc.collect()
        torch.cuda.empty_cache()
        gptq_model = AutoGPTQForCausalLM.from_quantized(
            directory,
            device="cuda:0",
            use_safetensors=config["use_safetensors"],
            disable_exllama=config["disable_exllama"],
            disable_exllamav2=config["disable_exllamav2"],
        )
        metrics = evaluate_model(
            gptq_model, tokenizer, eval_ids, "GPTQ 4-bit", disk_size=disk_size
        )
        del gptq_model
        gc.collect()
        torch.cuda.empty_cache()
    metrics["quantization_seconds"] = quantization_seconds
    write_results([metrics])
    progress("GPTQ benchmark complete")


def write_results(comparison_rows, rounding=False):
    csv_fields = ['label', 'max_new_tokens', 'repetitions_per_prompt', 'run_count', 'latency_seconds_avg', 'latency_seconds_max', 'generated_tokens_avg', 'tokens_per_second_avg', 'tokens_per_second_max', 'peak_cuda_allocated_mib_avg', 'peak_cuda_allocated_mib_max', 'peak_cuda_reserved_mib_avg', 'peak_cuda_reserved_mib_max', 'gpu_utilization_avg_percent', 'gpu_utilization_max_percent', 'nvidia_smi_memory_avg_mib', 'nvidia_smi_memory_max_mib', 'perplexity_wikitext2_test', 'boolq_accuracy_percent', 'boolq_correct', 'boolq_total', 'boolq_unparseable', 'model_disk_size_mib', 'quantization_seconds', 'profile_trace', 'profile_summary']
    if rounding:
        csv_fields += ['fraction', 'selection', 'fp4_group_size', 'eligible_weights', 'selected_weights', 'selected_fraction', 'selected_mean_abs_weight_error', 'error_threshold', 'estimated_packed_parameter_mib', 'selection_seconds']
    progress("Writing benchmark results")
    with open(os.path.join(OUTPUT_DIR, "quantization_benchmark_results.csv"), "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=csv_fields)
        writer.writeheader()
        for row in comparison_rows:
            csv_row = {key: row.get(key) for key in csv_fields}
            csv_row.update({"repetitions_per_prompt": REPETITIONS, "max_new_tokens": MAX_NEW_TOKENS})
            writer.writerow(csv_row)

    run_fields = ["label", "prompt_name", "repetition", "latency_seconds", "generated_tokens",
                  "tokens_per_second", "peak_cuda_allocated_mib", "peak_cuda_reserved_mib"]
    if rounding:
        run_fields = ["fraction", "selection"] + run_fields
    with open(os.path.join(OUTPUT_DIR, "quantization_benchmark_runs.csv"), "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=run_fields)
        writer.writeheader()
        for row in comparison_rows:
            for run in row["runs"]:
                writer.writerow({key: row[key] if key in ("fraction", "selection") else run[key]
                                 for key in run_fields})
    details = {
        "model_id": MODEL_ID,
        "gpu": torch.cuda.get_device_name(0),
        "prompts": PROMPTS,
        "repetitions_per_prompt": REPETITIONS,
        "max_new_tokens": MAX_NEW_TOKENS,
        "runs": {row["label"]: row["runs"] for row in comparison_rows},
        "boolq_dataset": "BoolQ validation",
        "boolq_prediction_policy": "First yes/no token; unparseable answers count as incorrect",
        "boolq_accuracy": {
            row["label"]: {
                key: row[key]
                for key in ("boolq_accuracy_percent", "boolq_correct", "boolq_total", "boolq_unparseable")
            }
            for row in comparison_rows if "boolq_accuracy_percent" in row
        },
        "profiles": {
            row["label"]: {
                key: row[key]
                for key in ("profile_trace", "profile_summary")
                if key in row
            }
            for row in comparison_rows if "profile_trace" in row
        },
    }
    if rounding:
        details["rounding"] = [
            {"fraction": row["fraction"], "selection": row["selection"], "label": row["label"]}
            for row in comparison_rows
        ]
    with open(os.path.join(OUTPUT_DIR, "benchmark_details.json"), "w", encoding="utf-8") as file:
        json.dump(details, file, indent=2)

