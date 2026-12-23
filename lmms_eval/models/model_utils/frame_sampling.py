"""Frame selection for decoded videos, independent of the answer model."""

from contextlib import nullcontext
from dataclasses import dataclass

import numpy as np


SAMPLING_METHODS = ("uniform", "motion", "spatial", "question")
CLIP_METHODS = ("spatial", "question")
DEFAULT_CANDIDATE_FRAMES = 128
_MOTION_BATCH_SIZE = 8


@dataclass(frozen=True)
class FrameSample:
    indices: np.ndarray
    candidates: np.ndarray
    cache_status: str = "not_applicable"


def validate_sampling_method(method):
    if method not in SAMPLING_METHODS:
        raise ValueError(f"sampling_method must be one of {', '.join(SAMPLING_METHODS)} (got {method!r})")


def _uniform_indices(total_frames, budget):
    return np.linspace(0, total_frames - 1, min(total_frames, budget), dtype=int)


def _candidate_indices(total_frames, budget, uniform):
    grid = _uniform_indices(total_frames, budget)
    if len(grid) == len(uniform):
        return uniform
    # Keep the exact baseline indices in the common grid, within the budget.
    extra = np.setdiff1d(grid, uniform, assume_unique=True)
    keep = _uniform_indices(len(extra), len(grid) - len(uniform))
    return np.sort(np.concatenate((uniform, extra[keep])))


def _validate_indices(indices, total_frames, max_frames):
    if len(indices) > max_frames or (len(indices) and (indices[0] < 0 or indices[-1] >= total_frames or np.any(np.diff(indices) <= 0))):
        raise ValueError("Frame selection must contain unique, time-ordered indices within the video and frame budget")


def no_timing(label, *, device=None):
    return nullcontext()


def decode_frames(video_reader, indices, phase=no_timing):
    with phase("video_decode"):
        return video_reader.get_batch(indices.tolist()).asnumpy()


def _motion_scores(video_reader, candidates, phase):
    scores = np.zeros(len(candidates), dtype=np.float64)
    previous = None
    for start in range(0, len(candidates), _MOTION_BATCH_SIZE):
        frames = decode_frames(video_reader, candidates[start : start + _MOTION_BATCH_SIZE], phase)
        with phase("frame_sampling"):
            for index, frame in enumerate(frames, start):
                if previous is not None:
                    difference = np.subtract(frame, previous, dtype=np.int16)
                    scores[index] = np.abs(difference, out=difference).mean()
                previous = frame
            previous = frames[-1].copy()
    return scores


def _top_k(scores, count):
    # Stable sorting gives earlier candidates priority for equal scores.
    return np.argsort(-scores, kind="stable")[:count]


def _k_center(features, count):
    chosen = np.empty(count, dtype=int)
    chosen[0] = 0
    nearest = np.full(len(features), np.inf, dtype=features.dtype)
    for index in range(1, count):
        last = chosen[index - 1]
        distances = 1 - np.clip(features @ features[last], -1, 1)
        np.minimum(nearest, distances, out=nearest)
        nearest[last] = -np.inf
        chosen[index] = np.argmax(nearest)
    return chosen


def _encode_candidates(video_reader, candidates, clip_sampler, phase):
    embeddings = []
    for start in range(0, len(candidates), clip_sampler.batch_size):
        frames = decode_frames(video_reader, candidates[start : start + clip_sampler.batch_size], phase)
        with phase("clip_image_encoding", device=clip_sampler.device):
            embeddings.append(clip_sampler.encode_images(frames))
    return np.concatenate(embeddings, axis=0)


def _clip_features(video_reader, candidates, question, clip_sampler, cache, video_path, phase):
    features = None
    cache_key = None
    cache_status = "disabled"
    if cache is not None:
        with phase("clip_image_cache"):
            cache_status = "unavailable"
            if video_path is not None:
                cache_key = cache.key(video_path, candidates, clip_sampler.cache_settings)
            if cache_key is not None:
                features = cache.load(cache_key, (len(candidates), clip_sampler.feature_dim))
                cache_status = "miss" if features is None else "hit"

    text_feature = None
    if features is None or question is not None:
        with clip_sampler.on_device():
            if features is None:
                features = _encode_candidates(video_reader, candidates, clip_sampler, phase)
            if question is not None:
                with phase("clip_text_encoding", device=clip_sampler.device):
                    text_feature = clip_sampler.encode_text(question)
        if cache_status == "miss":
            with phase("clip_image_cache"):
                cache.store(cache_key, features)
    return features, text_feature, cache_status


def sample_frames(
    video_reader,
    max_frames,
    method="uniform",
    *,
    candidate_frames=DEFAULT_CANDIDATE_FRAMES,
    question=None,
    clip_sampler=None,
    cache=None,
    video_path=None,
    phase=no_timing,
):
    """Select frames in time order and return the candidate grid for logging."""
    validate_sampling_method(method)
    if isinstance(max_frames, bool) or not isinstance(max_frames, int) or max_frames <= 0:
        raise ValueError("max_frames must be a positive integer")
    if isinstance(candidate_frames, bool) or not isinstance(candidate_frames, int) or candidate_frames <= 0:
        raise ValueError("candidate_frames must be a positive integer")
    if method == "question" and (not isinstance(question, str) or not question.strip()):
        raise ValueError("Question-aware sampling requires a non-empty question from the dataset")
    if method in CLIP_METHODS and clip_sampler is None:
        raise ValueError(f"{method} sampling requires a CLIP sampler")

    total_frames = len(video_reader)
    with phase("frame_sampling"):
        uniform = _uniform_indices(total_frames, max_frames)
        candidates = _candidate_indices(total_frames, max(max_frames, candidate_frames), uniform)
    count = min(len(candidates), max_frames)
    cache_status = "not_applicable"
    if method == "uniform" or not len(candidates):
        positions = None
    elif method == "motion":
        scores = _motion_scores(video_reader, candidates, phase)
        with phase("frame_sampling"):
            positions = _top_k(scores, count)
    else:
        clip_question = question if method == "question" else None
        features, text_feature, cache_status = _clip_features(video_reader, candidates, clip_question, clip_sampler, cache, video_path, phase)
        with phase("frame_sampling"):
            if method == "spatial":
                positions = _k_center(features, count)
            else:
                positions = _top_k(clip_sampler.cosine_similarity(features, text_feature), count)

    with phase("frame_sampling"):
        indices = uniform if positions is None else np.sort(candidates[positions])
        _validate_indices(indices, total_frames, max_frames)
    return FrameSample(indices, candidates, cache_status)
