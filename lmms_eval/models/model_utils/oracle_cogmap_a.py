"""Project annotated object centers onto the CogMap grid."""

import numpy as np

from lmms_eval.models.model_utils.cogmap import COGMAP_GRID_SIZE


def build_oracle_cogmap_a(scene_boxes, selected_boxes):
    """Place selected XY centers in the same square grid for the entire scene.

    The square encloses all annotated XY box bounds, with symmetric padding
    on the shorter axis. Floor each position to its cell and clip the upper
    boundary into the final cell. Preserve the input category and instance order.
    """
    try:
        bounds = np.asarray(
            [[box["min"][:2], box["max"][:2]] for boxes in scene_boxes.values() for box in boxes],
            dtype=float,
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Invalid scene box bounds for the oracle grid") from exc
    if bounds.ndim != 3 or bounds.shape[1:] != (2, 2) or not np.isfinite(bounds).all() or (bounds[:, 0] > bounds[:, 1]).any():
        raise ValueError("Invalid scene box bounds for the oracle grid")

    lower = bounds[:, 0].min(axis=0)
    upper = bounds[:, 1].max(axis=0)
    spans = upper - lower
    side = spans.max()
    if side <= 0:
        raise ValueError("Oracle grid requires a scene with nonzero horizontal extent")
    origin = lower - (side - spans) / 2
    cells_per_meter = COGMAP_GRID_SIZE / side

    grid = {}
    for category, boxes in selected_boxes.items():
        centers = np.asarray([box["centroid"][:2] for box in boxes], dtype=float)
        cells = np.floor((centers - origin) * cells_per_meter)
        grid[category] = np.clip(cells, 0, COGMAP_GRID_SIZE - 1).astype(int).tolist()
    return grid
