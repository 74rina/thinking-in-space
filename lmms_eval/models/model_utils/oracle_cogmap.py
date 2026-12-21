"""Ground-truth geometry for VSI-Bench relative-distance questions."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from lmms_eval.models.model_utils.cogmap import extract_categories_of_interest, serialize_grid_cogmap
from lmms_eval.models.model_utils.oracle_cogmap_a import build_oracle_cogmap_a
from lmms_eval.models.model_utils.oracle_cogmap_b import build_oracle_cogmap_b
from lmms_eval.models.model_utils.oracle_cogmap_c import build_oracle_cogmap_c


_META_INFO_DIR = Path(__file__).resolve().parents[3] / "data" / "meta_info"
_SUPPORTED_DATASETS = ("arkitscenes", "scannet", "scannetpp")
ORACLE_COGMAP_MODES = ("A", "B", "C")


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


def _validate_box(annotation, location, *, use_orientation):
    try:
        center = np.asarray(annotation["centroid"], dtype=float)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid object center in oracle metadata for {location}") from exc
    if center.shape != (3,) or not np.isfinite(center).all():
        raise ValueError(f"Invalid object center in oracle metadata for {location}")

    if not use_orientation:
        return
    try:
        # Metadata stores each XYZ axis vector as one row.
        axes = np.asarray(annotation["normalizedAxes"], dtype=float).reshape(3, 3)
        lengths = np.asarray(annotation["axesLengths"], dtype=float)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid oriented box in oracle metadata for {location}") from exc
    if (
        lengths.shape != (3,)
        or not np.isfinite(lengths).all()
        or (lengths < 0).any()
        or not np.allclose(axes @ axes.T, np.eye(3), atol=1e-5)
    ):
        raise ValueError(f"Invalid oriented box in oracle metadata for {location}")


def build_oracle_cogmap(doc, mode):
    """Read the scene annotations and serialize the requested oracle representation."""
    if mode not in ORACLE_COGMAP_MODES:
        raise ValueError(f"Unknown Oracle Cognitive Map mode: {mode!r}")
    categories = extract_categories_of_interest(doc)
    if len(categories) != 5:
        raise ValueError("Oracle Cognitive Map requires four distinct candidates and a distinct reference category")
    reference = categories[-1]
    categories = [reference, *categories[:-1]]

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
    selected_boxes = {}
    for category in categories:
        instances = object_boxes.get(category)
        if not isinstance(instances, list) or not instances:
            raise ValueError(f"Missing instances of {category!r} in oracle metadata for {location}")
        if category == reference and len(instances) != 1:
            raise ValueError(f"Expected exactly one instance of reference {reference!r} in oracle metadata for {location}")
        for index, instance in enumerate(instances):
            _validate_box(instance, f"{location} {category!r} instance {index}", use_orientation=mode == "B")
        selected_boxes[category] = instances

    if mode == "A":
        return serialize_grid_cogmap(build_oracle_cogmap_a(object_boxes, selected_boxes), categories)
    if mode == "B":
        cogmap = build_oracle_cogmap_b(selected_boxes)
    else:
        cogmap = build_oracle_cogmap_c(selected_boxes)
    return json.dumps(cogmap, ensure_ascii=False, allow_nan=False)
