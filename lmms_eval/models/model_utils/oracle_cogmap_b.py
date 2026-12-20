"""Represent the annotated oriented bounding box of every selected instance."""


def build_oracle_cogmap_b(selected_boxes):
    """Return one list of oriented bounding boxes per category in scene meters."""
    return {
        category: [
            {
                "centroid": list(box["centroid"]),
                "axesLengths": list(box["axesLengths"]),
                "normalizedAxes": list(box["normalizedAxes"]),
            }
            for box in boxes
        ]
        for category, boxes in selected_boxes.items()
    }
