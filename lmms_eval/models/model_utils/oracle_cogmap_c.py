"""Represent pairwise distances between annotated object categories."""

from itertools import combinations
from math import dist


def build_oracle_cogmap_c(selected_boxes):
    """Return the minimum 3D centroid distance in meters for each category pair."""
    distances = {}
    for (left, left_boxes), (right, right_boxes) in combinations(selected_boxes.items(), 2):
        pair = f"{left}-{right}"
        if pair in distances:
            raise ValueError(f"Multiple oracle category pairs have the same key {pair!r}")
        distances[pair] = min(
            dist(left_box["centroid"], right_box["centroid"])
            for left_box in left_boxes
            for right_box in right_boxes
        )
    return distances
