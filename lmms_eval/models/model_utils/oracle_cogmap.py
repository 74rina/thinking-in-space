"""Ground-truth geometry for VSI-Bench relative-distance questions."""

import json
from functools import lru_cache
from itertools import combinations, product
from pathlib import Path

import numpy as np

from lmms_eval.models.model_utils.cogmap import extract_categories_of_interest


_META_INFO_DIR = Path(__file__).resolve().parents[3] / "data" / "meta_info"
_SUPPORTED_DATASETS = ("arkitscenes", "scannet", "scannetpp")
_BOUND_SIGNS = {count: np.array(list(product((-1, 1), repeat=count))) for count in range(3, 7)}


@lru_cache(maxsize=len(_SUPPORTED_DATASETS))
def _load_scene_metadata(dataset):
    path = _META_INFO_DIR / f"{dataset}_meta_info_val.json"
    try:
        scenes = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot load oracle scene metadata from {path}: {exc}") from exc
    if not isinstance(scenes, dict):
        raise ValueError(f"Expected a scene ID mapping in oracle metadata at {path}")
    return scenes


def _read_box(annotation, location):
    try:
        center = np.asarray(annotation["centroid"], dtype=float)
        # Metadata stores consecutive XYZ axis vectors. The solver uses columns.
        axes = np.asarray(annotation["normalizedAxes"], dtype=float).reshape(3, 3).T
        half_extents = np.asarray(annotation["axesLengths"], dtype=float) / 2
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid oriented box in oracle metadata for {location}") from exc
    if (
        center.shape != (3,)
        or half_extents.shape != (3,)
        or not np.isfinite(center).all()
        or not np.isfinite(half_extents).all()
        or (half_extents < 0).any()
        or not np.allclose(axes.T @ axes, np.eye(3), atol=1e-5)
    ):
        raise ValueError(f"Invalid oriented box in oracle metadata for {location}")
    return center, axes, half_extents


def _nearest_box_distance(first, second):
    first_center, first_axes, first_half_extents = first
    second_center, second_axes, second_half_extents = second
    offset = first_center - second_center
    axes = np.column_stack((first_axes, -second_axes))
    half_extents = np.concatenate((first_half_extents, second_half_extents))

    # Minimize the squared length of offset + axes @ coordinates with each
    # coordinate inside its box extent. An optimum can be chosen with at most
    # three independent free coordinates, since the residual has dimension 3.
    smallest_squared_distance = float("inf")
    for free_count in range(4):
        for free in combinations(range(6), free_count):
            fixed = tuple(index for index in range(6) if index not in free)
            fixed_values = _BOUND_SIGNS[len(fixed)] * half_extents[list(fixed)]
            residuals = offset + fixed_values @ axes[:, fixed].T
            if free:
                basis = axes[:, free]
                coordinates, _, rank, _ = np.linalg.lstsq(basis, -residuals.T, rcond=None)
                if rank < free_count:
                    continue
                bounds = half_extents[list(free), None] + 1e-9
                feasible = (np.abs(coordinates) <= bounds).all(axis=0)
                residuals = residuals[feasible] + coordinates[:, feasible].T @ basis.T

            squared_distances = (residuals * residuals).sum(axis=1)
            smallest_squared_distance = min(smallest_squared_distance, squared_distances.min(initial=float("inf")))
            if smallest_squared_distance < 1e-18:
                return 0.0

    return float(np.sqrt(smallest_squared_distance))


def build_oracle_cogmap(doc):
    """Return the reference and its nearest annotated instance distance for each choice."""
    categories = extract_categories_of_interest(doc)
    if len(categories) != 5:
        raise ValueError("Oracle Cognitive Map requires four distinct candidates and a distinct reference category")
    *candidates, reference = categories

    dataset = doc.get("dataset")
    scene_name = doc.get("scene_name")
    if dataset not in _SUPPORTED_DATASETS:
        raise ValueError(f"No oracle metadata for VSI-Bench dataset {dataset!r}")
    if not isinstance(scene_name, str) or not scene_name:
        raise ValueError(f"Missing or invalid VSI-Bench scene ID for oracle metadata in {dataset!r}: {scene_name!r}")
    scene = _load_scene_metadata(dataset).get(scene_name)
    location = f"{dataset}/{scene_name}"
    if scene is None:
        raise ValueError(f"No oracle metadata for VSI-Bench scene {location}")
    if not isinstance(scene, dict) or not isinstance(scene.get("object_bbox"), dict):
        raise ValueError(f"Missing object_bbox mapping in oracle metadata for {location}")

    object_boxes = scene["object_bbox"]
    reference_boxes = object_boxes.get(reference)
    if not isinstance(reference_boxes, list) or len(reference_boxes) != 1:
        raise ValueError(f"Expected exactly one instance of reference {reference!r} in oracle metadata for {location}")
    reference_box = _read_box(reference_boxes[0], f"{location} {reference!r}")

    distances = {}
    for candidate in candidates:
        instances = object_boxes.get(candidate)
        if not isinstance(instances, list) or not instances:
            raise ValueError(f"Missing instances of candidate {candidate!r} in oracle metadata for {location}")
        distances[candidate] = min(
            _nearest_box_distance(reference_box, _read_box(instance, f"{location} {candidate!r} instance {index}"))
            for index, instance in enumerate(instances)
        )
    return json.dumps({"reference": reference, "min_distances_m": distances}, ensure_ascii=False, allow_nan=False)
