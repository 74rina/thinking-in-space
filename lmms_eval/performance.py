"""Shared, opt-in generation measurements and per-sample execution traces.

CUDA peaks are measured in consecutive, non-overlapping intervals, including
the gaps between generation calls. No cache eviction or per-token GPU sync is
performed. Streamer timestamps include the cost of transferring token IDs to CPU.
"""

import copy
import hashlib
import inspect
import math
import re
import sys
import time
import uuid
from collections import defaultdict
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
from transformers.generation.streamers import BaseStreamer


_PEAK_MEMORY_METRICS = ("peak_memory_bytes", "peak_memory_reserved_bytes")
_MEMORY_METRICS = (*_PEAK_MEMORY_METRICS, "memory_allocated_bytes", "memory_reserved_bytes")
_SAMPLING_PHASES = ("video_decode", "frame_sampling", "clip_image_encoding", "clip_text_encoding", "clip_image_cache", "sampling")
_VIDEO_ANSWER_METRICS = ("vision_encoding_seconds", "llm_prefill_seconds", "decode_seconds", "visual_tokens")


def context_hash(context):
    return hashlib.sha256(context.encode("utf-8")).hexdigest()


def _cuda_device(device):
    # In particular, never call any CUDA API for a CPU measurement.
    return str(device).split(":", 1)[0] == "cuda" and torch.cuda.is_available()


def _synchronize(device):
    if _cuda_device(device):
        torch.cuda.synchronize(device)


class TokenTimingStreamer(BaseStreamer):
    """Observe token IDs without decoding them or changing generation.

    The pinned transformers generation loop first puts input_ids (also when
    inputs_embeds caused that tensor to be empty), then puts next_tokens.cpu().
    This implementation deliberately supports one returned sequence only.
    """

    def __init__(self):
        self.first_token_time = None
        self.last_token_time = None
        self.output_tokens = 0
        self.prompt_received = False
        self.chunked_tokens = False

    def put(self, value):
        if not self.prompt_received:
            self.prompt_received = True
            return
        count = value.numel()
        if count == 0:
            return
        now = time.perf_counter()
        if self.first_token_time is None:
            self.first_token_time = now
        self.last_token_time = now
        self.output_tokens += count
        self.chunked_tokens = self.chunked_tokens or count != 1

    def end(self):
        pass


@dataclass
class GenerationMetrics:
    generation_seconds: float
    ttft_seconds: Optional[float]
    tpot_seconds: Optional[float]
    output_tokens: Optional[int]
    peak_memory_bytes: Optional[int]
    first_token_time: Optional[float] = None
    unavailable_metrics: Optional[dict] = None
    memory_allocated_bytes: Optional[int] = None
    memory_reserved_bytes: Optional[int] = None
    peak_memory_reserved_bytes: Optional[int] = None

    def to_dict(self):
        fields = ("generation_seconds", "ttft_seconds", "tpot_seconds", "output_tokens", *_MEMORY_METRICS)
        result = {name: getattr(self, name) for name in fields}
        if self.unavailable_metrics:
            result["unavailable_metrics"] = dict(self.unavailable_metrics)
        return result


def _streaming_unavailable(generate_fn, kwargs):
    owner = getattr(generate_fn, "__self__", None)
    config = kwargs.get("generation_config") or getattr(owner, "generation_config", None)

    def option(name, default):
        value = kwargs.get(name)
        return value if value is not None else getattr(config, name, default)

    if option("num_beams", 1) != 1:
        return "transformers does not support streamers with beam search"
    if option("num_return_sequences", 1) != 1:
        return "token timing supports one returned sequence only"
    if kwargs.get("streamer") is not None:
        return "an existing streamer was preserved without replacing it"
    if kwargs.get("assistant_model") is not None or option("prompt_lookup_num_tokens", None) is not None:
        return "assisted decoding can return multiple tokens per callback"
    try:
        parameters = inspect.signature(generate_fn).parameters.values()
    except (TypeError, ValueError):
        return "generate callable signature could not be inspected for streamer support"
    if not any(parameter.name == "streamer" or parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in parameters):
        return "generate callable does not accept a streamer"
    return None


def measure_generation(generate_fn, generation_kwargs, device, generation_args=(), enabled=True):
    """Execute exactly once, preserving outputs, kwargs, and stopping criteria."""
    if not enabled:
        return generate_fn(*generation_args, **generation_kwargs), None
    kwargs = dict(generation_kwargs)
    reason = _streaming_unavailable(generate_fn, kwargs)
    streamer = TokenTimingStreamer() if reason is None else None
    if streamer is not None:
        kwargs["streamer"] = streamer
    cuda = _cuda_device(device)
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    outputs = generate_fn(*generation_args, **kwargs)
    if cuda:
        torch.cuda.synchronize(device)
    finished = time.perf_counter()
    unavailable = {}
    first = None
    ttft = None
    tpot = None
    tokens = None
    if streamer is None:
        for metric in ("ttft_seconds", "tpot_seconds", "output_tokens"):
            unavailable[metric] = reason
    elif not streamer.prompt_received:
        for metric in ("ttft_seconds", "tpot_seconds", "output_tokens"):
            unavailable[metric] = "generation did not invoke the streamer"
    else:
        tokens = streamer.output_tokens
        if tokens == 0:
            unavailable["ttft_seconds"] = "no generated token was observed"
            unavailable["tpot_seconds"] = "at least two generated tokens are required"
        elif streamer.chunked_tokens:
            unavailable["ttft_seconds"] = "callback returned a token block; individual token timestamps are unavailable"
            unavailable["tpot_seconds"] = "callback returned a token block; individual token timestamps are unavailable"
        else:
            first = streamer.first_token_time
            ttft = first - started
            if tokens > 1:
                tpot = (streamer.last_token_time - first) / (tokens - 1)
            else:
                unavailable["tpot_seconds"] = "at least two generated tokens are required"
    if not cuda:
        unavailable.update(dict.fromkeys(_MEMORY_METRICS, "CUDA allocator memory is unavailable for this device"))
    metrics = GenerationMetrics(
        generation_seconds=finished - started,
        ttft_seconds=ttft,
        tpot_seconds=tpot,
        output_tokens=tokens,
        peak_memory_bytes=torch.cuda.max_memory_allocated(device) if cuda else None,
        first_token_time=first,
        unavailable_metrics=unavailable,
        memory_allocated_bytes=torch.cuda.memory_allocated(device) if cuda else None,
        memory_reserved_bytes=torch.cuda.memory_reserved(device) if cuda else None,
        peak_memory_reserved_bytes=torch.cuda.max_memory_reserved(device) if cuda else None,
    )
    return outputs, metrics


class PerformanceRecorder:
    """Own sample records and the experiment-wide trace budget for one model."""

    def __init__(self, enable_metrics=False, enable_profiler=False, max_samples=3, device="cpu", trace_dir=None, sampling_configuration=None):
        if not isinstance(enable_metrics, bool) or not isinstance(enable_profiler, bool):
            raise ValueError("Performance flags must be booleans")
        if isinstance(max_samples, bool) or not isinstance(max_samples, int) or max_samples <= 0:
            raise ValueError("profiler_max_samples must be a positive integer")
        self.enable_metrics = enable_metrics
        self.enable_profiler = enable_profiler
        self.max_samples = max_samples
        self.device = device
        self.sampling_configuration = sampling_configuration
        self.trace_dir = Path(trace_dir) if trace_dir is not None else None
        self.records = []
        self._profiled_samples = 0
        self.run_id = uuid.uuid4().hex[:12]

    @property
    def configuration(self):
        result = {
            "enable_performance_metrics": self.enable_metrics,
            "enable_profiler": self.enable_profiler,
            "profiler_max_samples": self.max_samples,
            "torch_version": getattr(torch, "__version__", None),
            "transformers_version": getattr(sys.modules.get("transformers"), "__version__", None),
            "memory_definition": "PyTorch CUDA allocator bytes, including model weights. Current values are sampled at the end of each stage or sample. Peaks cover the full measured interval.",
            "token_definition": "streamed generated token IDs including EOS, excluding the initial prompt callback",
            "timing_overhead": "streamer CPU transfers and interval synchronization; profiler adds further overhead when enabled",
        }
        if self.sampling_configuration is not None:
            result["sampling"] = self.sampling_configuration
        return result

    def configure(self, trace_dir=None):
        if trace_dir is not None:
            self.trace_dir = Path(trace_dir)

    def reset(self):
        self.records.clear()
        self._profiled_samples = 0
        self.run_id = uuid.uuid4().hex[:12]

    def validate_model(self, model):
        """Reject multi-GPU placement rather than report a partial device peak."""
        mapping = getattr(model, "hf_device_map", None)
        placements = list(mapping.values()) if isinstance(mapping, dict) else []
        if not placements and callable(getattr(model, "parameters", None)):
            placements = [parameter.device for parameter in model.parameters()]
        cuda_devices = set()
        for placement in placements:
            name = f"cuda:{placement}" if isinstance(placement, int) else str(placement)
            if name == "cuda":
                name = f"cuda:{torch.cuda.current_device()}"
            if name.startswith("cuda:"):
                cuda_devices.add(name)
        if len(cuda_devices) > 1:
            raise ValueError("Performance measurement supports a single GPU; the model is placed on multiple CUDA devices")
        measured = str(self.device)
        if measured == "cuda" and cuda_devices:
            measured = f"cuda:{torch.cuda.current_device()}"
        if cuda_devices and measured not in cuda_devices:
            raise ValueError("Performance measurement device must match the model's single CUDA device")

    def sample(self, task, split, doc_id, question_type, cogmap_applied, request_context="", *, map_cache_applicable=True):
        return SampleMeasurement(
            self, task, split, doc_id, question_type, cogmap_applied, request_context,
            map_cache_applicable=map_cache_applicable,
        )


class SampleMeasurement:
    def __init__(self, recorder, task, split, doc_id, question_type, cogmap_applied, request_context, *, map_cache_applicable=True):
        self.recorder = recorder
        self.identity = {"task": task, "split": split, "doc_id": doc_id, "question_type": question_type, "request_context_hash": context_hash(request_context)}
        self.cogmap_applied = bool(cogmap_applied)
        self.map_cache_hit = False if cogmap_applied and map_cache_applicable else None
        self.generations = {}
        self.peaks = []
        self.reserved_peaks = []
        self.started = None
        self.video_started = None
        self.sampling = None
        self.visual_tokens = None
        self._timings = defaultdict(float)
        self.profiler = None
        self.trace_path = None
        self._in_phase = False

    def __enter__(self):
        recorder = self.recorder
        if recorder.enable_profiler and recorder._profiled_samples < recorder.max_samples:
            if recorder.trace_dir is None:
                raise ValueError("Profiler requires an experiment output directory for trace files")
            recorder.trace_dir.mkdir(parents=True, exist_ok=True)
            recorder._profiled_samples += 1
            suffix = "_".join(re.sub(r"[^A-Za-z0-9_.-]", "_", str(self.identity[key]))[:60] for key in ("task", "split", "doc_id"))
            self.trace_path = recorder.trace_dir / f"{recorder.run_id}_{suffix}_{self.identity['request_context_hash'][:12]}_{recorder._profiled_samples}.json"
            activities = [torch.profiler.ProfilerActivity.CPU]
            if _cuda_device(recorder.device):
                activities.append(torch.profiler.ProfilerActivity.CUDA)
            self.profiler = torch.profiler.profile(activities=activities, profile_memory=True, record_shapes=False, with_stack=False)
            self.profiler.__enter__()
        if recorder.enable_metrics:
            _synchronize(recorder.device)
            self._start_segment()
            self.started = time.perf_counter()
        return self

    def _start_segment(self):
        if self.recorder.enable_metrics and _cuda_device(self.recorder.device):
            torch.cuda.reset_peak_memory_stats(self.recorder.device)

    def _finish_segment(self):
        device = self.recorder.device
        if self.recorder.enable_metrics and _cuda_device(device):
            torch.cuda.synchronize(device)
            self.peaks.append(torch.cuda.max_memory_allocated(device))
            self.reserved_peaks.append(torch.cuda.max_memory_reserved(device))

    @contextmanager
    def phase(self, label):
        if self._in_phase:
            raise RuntimeError("Performance measurement phases must not be nested")
        self._in_phase = True
        self._finish_segment()
        self._start_segment()
        try:
            with torch.profiler.record_function(label) if self.profiler is not None else nullcontext():
                yield
        finally:
            self._finish_segment()
            self._start_segment()
            self._in_phase = False

    @contextmanager
    def timed(self, label, *, device=None):
        """Time a substage without resetting the enclosing CUDA peak interval."""
        if self.recorder.enable_metrics:
            _synchronize(device)
            started = time.perf_counter()
        try:
            with torch.profiler.record_function(label) if self.profiler is not None else nullcontext():
                yield
        finally:
            if self.recorder.enable_metrics:
                _synchronize(device)
                self._timings[label] += time.perf_counter() - started

    def start_video(self):
        if self.recorder.enable_metrics:
            self.video_started = time.perf_counter()

    def record_frame_selection(self, video_path, method, selection):
        self.sampling = {
            "video_path": str(video_path),
            "method": method,
            "candidate_frame_indices": selection.candidates.tolist(),
            "selected_frame_indices": selection.indices.tolist(),
            "selected_frame_count": len(selection.indices),
            "clip_image_cache_status": selection.cache_status,
        }

    @contextmanager
    def _time_forward(self, module, label, *, first_only=False, text_tokens=None):
        with ExitStack() as interval:
            def before_forward(module, args, kwargs):
                if text_tokens is not None and kwargs.get("inputs_embeds") is not None:
                    count = kwargs["inputs_embeds"].shape[-2] - text_tokens
                    self.visual_tokens = int(count) if count >= 0 else None
                interval.enter_context(self.timed(label, device=self.recorder.device))

            def after_forward(module, args, output):
                interval.close()
                if first_only:
                    before.remove()
                    after.remove()

            with module.register_forward_pre_hook(before_forward, with_kwargs=True) as before, module.register_forward_hook(after_forward) as after:
                yield

    @contextmanager
    def _time_video_answer(self, generate_fn, text_tokens):
        model = getattr(generate_fn, "__self__", None)
        vision = model.get_vision_tower() if callable(getattr(model, "get_vision_tower", None)) else None
        with ExitStack() as stack:
            if isinstance(vision, torch.nn.Module):
                stack.enter_context(self._time_forward(vision, "vision_encoding"))
            if isinstance(model, torch.nn.Module):
                stack.enter_context(self._time_forward(model, "llm_prefill", first_only=True, text_tokens=text_tokens))
            yield

    def generate(self, stage, generate_fn, generation_args=(), generation_kwargs=None, *, text_tokens=None):
        if stage not in ("map", "answer"):
            raise ValueError("Generation stage must be map or answer")
        if self._in_phase:
            raise RuntimeError("Generation measurements must not be nested inside a phase")
        self._finish_segment()
        with torch.profiler.record_function(f"{stage}_generation") if self.profiler is not None else nullcontext():
            with self._time_video_answer(generate_fn, text_tokens) if stage == "answer" and self.sampling is not None else nullcontext():
                outputs, metrics = measure_generation(
                    generate_fn, generation_kwargs or {}, self.recorder.device, generation_args, enabled=self.recorder.enable_metrics
                )
        if metrics is not None:
            self.generations[stage] = metrics
            if metrics.peak_memory_bytes is not None:
                self.peaks.append(metrics.peak_memory_bytes)
                self.reserved_peaks.append(metrics.peak_memory_reserved_bytes)
        self._start_segment()
        return outputs

    def mark_map_cache_hit(self):
        self.map_cache_hit = True
        if self.recorder.enable_metrics:
            self.generations["map"] = GenerationMetrics(0.0, None, None, 0, None)

    def __exit__(self, exc_type, exc, traceback):
        self._finish_segment()
        finished = time.perf_counter() if self.recorder.enable_metrics else None
        device = self.recorder.device
        allocated = torch.cuda.memory_allocated(device) if self.peaks else None
        reserved = torch.cuda.memory_reserved(device) if self.peaks else None
        if self.profiler is not None:
            self.profiler.__exit__(exc_type, exc, traceback)
            # Serialization is intentionally outside the sample inference timer.
            self.profiler.export_chrome_trace(str(self.trace_path))
        if exc_type is not None:
            return False
        answer = self.generations.get("answer")
        mapping = self.generations.get("map") if self.cogmap_applied else None
        stages = [value for value in (mapping, answer) if value is not None]
        total = {
            "generation_seconds": sum(value.generation_seconds for value in stages) if self.recorder.enable_metrics else None,
            "inference_seconds": finished - self.started if finished is not None else None,
            "ttft_seconds": answer.first_token_time - self.started if answer is not None and answer.first_token_time is not None else None,
            "peak_memory_bytes": max(self.peaks) if self.peaks else None,
            "memory_allocated_bytes": allocated,
            "memory_reserved_bytes": reserved,
            "peak_memory_reserved_bytes": max(self.reserved_peaks) if self.reserved_peaks else None,
            "output_tokens": sum(value.output_tokens for value in stages) if stages and all(value.output_tokens is not None for value in stages) else None,
        }
        performance = {
            "cogmap_applied": self.cogmap_applied,
            "map_cache_hit": self.map_cache_hit,
            "map": mapping.to_dict() if mapping is not None else None,
            "answer": answer.to_dict() if answer is not None else None,
            "total": total,
            "profiler_enabled": self.recorder.enable_profiler,
            "profiled": self.profiler is not None,
            "trace_path": str(self.trace_path) if self.trace_path is not None else None,
        }
        if self.sampling is not None:
            performance["sampling"] = {
                **self.sampling,
                **{f"{phase}_seconds": self._timings.get(phase, 0.0) if self.recorder.enable_metrics else None for phase in _SAMPLING_PHASES},
            }
            first_token = answer.first_token_time if answer is not None else None
            total["e2e_ttft_seconds"] = first_token - self.video_started if first_token is not None and self.video_started is not None else None
            if answer is not None:
                performance["answer"].update(
                    vision_encoding_seconds=self._timings.get("vision_encoding"),
                    llm_prefill_seconds=self._timings.get("llm_prefill"),
                    decode_seconds=answer.generation_seconds - answer.ttft_seconds if answer.ttft_seconds is not None else None,
                    visual_tokens=self.visual_tokens,
                )
        self.recorder.records.append({**self.identity, "performance": performance})
        return False


def _stats(values, *, include_sum=False, include_max=False):
    valid = [value for value in values if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)]
    result = {"mean": sum(valid) / len(valid) if valid else None, "valid_samples": len(valid)}
    if include_sum:
        result["sum"] = sum(valid) if valid else None
    if include_max:
        result["max"] = max(valid) if valid else None
    return result


def _aggregate_group(records):
    performances = [record["performance"] for record in records]
    applied = [item for item in performances if item.get("cogmap_applied")]
    cache_lookups = [item["map_cache_hit"] for item in applied if item.get("map_cache_hit") is not None]
    result = {"sample_count": len(records), "cogmap_applied_count": len(applied), "map_cache_hit_count": sum(cache_lookups)}
    result["map_cache_hit_rate"] = result["map_cache_hit_count"] / len(cache_lookups) if cache_lookups else None
    sampling = [item["sampling"] for item in performances if item.get("sampling") is not None]
    for stage in ("map", "answer", "total"):
        data = [item[stage] for item in performances if item.get(stage) is not None]
        stage_metrics = ("inference_seconds", "ttft_seconds") if stage == "total" else ("ttft_seconds", "tpot_seconds")
        metrics = ("generation_seconds", *stage_metrics, "output_tokens", *_MEMORY_METRICS)
        if sampling and stage == "answer":
            metrics += _VIDEO_ANSWER_METRICS
        if sampling and stage == "total":
            metrics += ("e2e_ttft_seconds",)
        result[stage] = {
            metric: _stats([item.get(metric) for item in data], include_sum=metric in ("generation_seconds", "output_tokens"), include_max=metric in _PEAK_MEMORY_METRICS)
            for metric in metrics
        }
        if stage == "map":
            misses = [item["map"].get("generation_seconds") for item in applied if item.get("map_cache_hit") is False and item.get("map") is not None]
            result[stage]["cache_miss_generation_seconds"] = _stats(misses, include_sum=True)
    if sampling:
        result["sampling"] = {f"{phase}_seconds": _stats([item.get(f"{phase}_seconds") for item in sampling]) for phase in _SAMPLING_PHASES}
        result["sampling"]["selected_frame_count"] = _stats([item["selected_frame_count"] for item in sampling])
    return result


def aggregate_performance(records):
    """Aggregate actual observations; missing values never become zero."""
    records = list(records.values()) if isinstance(records, dict) else list(records)
    modes = {record["performance"].get("profiler_enabled", False) for record in records}
    if len(modes) > 1:
        raise ValueError("Profiler-enabled and ordinary performance measurements must not be aggregated together")
    groups = defaultdict(list)
    cache_groups = defaultdict(list)
    for record in records:
        groups[record.get("question_type") or "unknown"].append(record)
        sampling = record["performance"].get("sampling")
        if sampling is not None:
            cache_groups[sampling["clip_image_cache_status"]].append(record)
    result = {
        "sample_count": len(records),
        "profiler_enabled": next(iter(modes)) if modes else None,
        "overall": _aggregate_group(records),
        "by_question_type": {name: _aggregate_group(values) for name, values in sorted(groups.items())},
    }
    if cache_groups:
        result["by_clip_image_cache_status"] = {name: _aggregate_group(values) for name, values in sorted(cache_groups.items())}
    return result


def configure_evaluation_performance(lm, evaluation_tracker=None, cli_args=None):
    """Start a fresh measured experiment using the existing result directory."""
    recorder = getattr(lm, "performance_recorder", None)
    if recorder is None:
        return None
    output_path = getattr(cli_args, "output_path", None) or getattr(evaluation_tracker, "output_path", None)
    if output_path is not None:
        if evaluation_tracker is not None:
            evaluation_tracker.output_path = output_path
        output = Path(output_path)
        tracker = getattr(evaluation_tracker, "general_config_tracker", None)
        model_name = getattr(tracker, "model_name_sanitized", None)
        recorder.configure(trace_dir=(output / model_name if model_name else output) / "traces")
    recorder.reset()
    if hasattr(lm, "cogmap_cache"):
        lm.cogmap_cache.clear()
    return recorder


def _request_identity(request):
    if getattr(request, "request_type", "generate_until") != "generate_until":
        return None
    args = request.args
    if len(args) != 6:
        return None
    context, _, _, doc_id, task, split = args
    return task, split, str(doc_id), context_hash(context)


def _record_identity(record):
    return record["task"], record["split"], str(record["doc_id"]), record["request_context_hash"]


def select_evaluation_records(records, requests):
    """Exclude explanation calls and unrelated prompts sharing a document ID."""
    identities = {_request_identity(request) for request in requests}
    return [record for record in records if _record_identity(record) in identities]


def sample_performance(records, request):
    matching = [record["performance"] for record in records if _record_identity(record) == _request_identity(request)]
    if not matching:
        return None
    result = copy.deepcopy(matching[0])
    if len(matching) > 1:
        result["repeated_measurements"] = copy.deepcopy(matching)
    return result
