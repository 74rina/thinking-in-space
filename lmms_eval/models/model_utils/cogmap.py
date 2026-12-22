"""Cognitive Maps.

The predicted map prompt and Relative Distance template follow the reference
implementation in the repository's cogmap branch.
"""

import ast
import json
import math
import re

from lmms_eval.vsibench_text import OBJ_REL_DISTANCE_TEMPLATE as OBJ_REL_DISTANCE_TEMPLATE, match_relative_distance_question, reorder_relative_distance_question


COGMAP_GRID_SIZE = 10
COGMAP_PROMPT_VERSION = "appendix-b4-v1"

# Match braces separately from quoted strings, including escaped quotes.
_MAP_TOKEN = re.compile(r"""[{}]|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'""", re.DOTALL)

COGMAP_PROMPT_TEMPLATE = """[Task]
This video captures an indoor scene. Your objective is to identify specific objects within the video, understand the spatial arrangement of the scene, and estimate the center point of each object, assuming the entire scene is represented by a 10x10 grid.

[Rule]
1. We provide the categories to care about in this scene: {categories_of_interest}. Focus ONLY on these categories.
2. Estimate the center location of each instance within the provided categories, assuming the entire scene is represented by a 10x10 grid.
3. If a category contains multiple instances, include all of them.
4. Each object's estimated location should accurately reflect its real position in the scene, preserving the relative spatial relationships among all objects.

[Output]
Present the estimated center locations for each object as a list within a dictionary.
STRICTLY follow this JSON format:
{{"category name": [(x_1, y_1), ...], ...}}"""


def extract_categories_of_interest(doc, *, reference_first=False, candidate_order=None):
    """Read the four candidates and reference object, never ground truth.

    Keep their spelling and first-occurrence order, removing exact duplicates.
    A malformed supported question is an error, not a baseline fallback.
    """
    if doc.get("question_type") != "object_rel_distance":
        raise ValueError("Cognitive Maps support only object_rel_distance questions")
    question = reorder_relative_distance_question(doc, candidate_order) if candidate_order else doc["question"]
    match = match_relative_distance_question(question)
    if match is None:
        raise ValueError("Cannot extract Cognitive Map categories from the VSI-Bench Relative Distance question")
    categories = [category.strip() for category in match.groups()]
    if any(not category for category in categories):
        raise ValueError("Cognitive Map categories must be nonempty")
    if reference_first:
        *candidates, reference = categories
        categories = [reference, *candidates]
    return list(dict.fromkeys(categories))


def build_cogmap_prompt(categories):
    return COGMAP_PROMPT_TEMPLATE.format(categories_of_interest=list(categories))


def _is_grid_point(value):
    return isinstance(value, (list, tuple)) and len(value) == 2 and all(
        type(coordinate) is int or (type(coordinate) is float and math.isfinite(coordinate))
        for coordinate in value
    )


def serialize_grid_cogmap(cogmap, categories):
    """Give both grid-map sources the same key order and coordinate format."""
    grid = {}
    for category in categories:
        points = cogmap.get(category, [])
        if not isinstance(points, (list, tuple)):
            points = []
        elif _is_grid_point(points):
            points = [points]
        grid[category] = [list(point) for point in points if _is_grid_point(point)]
    return json.dumps(grid, ensure_ascii=False, allow_nan=False)


def _map_objects(text):
    start = text.find("{")
    if start == -1:
        return
    depth = 0
    for match in _MAP_TOKEN.finditer(text, start):
        if match[0] == "{":
            if depth == 0:
                start = match.start()
            depth += 1
        elif match[0] == "}" and depth > 0:
            depth -= 1
            if depth == 0:
                yield text[start : match.end()]


def normalize_predicted_cogmap(text, categories):
    """Extract generated coordinates from JSON or the legacy tuple format."""
    for candidate in _map_objects(text):
        try:
            cogmap = json.loads(candidate)
        except (ValueError, RecursionError):
            try:
                cogmap = ast.literal_eval(candidate)
            except (SyntaxError, TypeError, ValueError, RecursionError):
                continue
        if isinstance(cogmap, dict) and any(category in cogmap for category in categories):
            return serialize_grid_cogmap(cogmap, categories)
    return serialize_grid_cogmap({}, categories)


_ORACLE_MAP_INSTRUCTIONS = {
    "B": (
        "The map lists the objects' oriented 3D bounding boxes. "
        "Each box has a centroid and axis lengths in meters, plus three consecutive XYZ axis vectors. "
        "Measure distances between the closest points of the boxes."
    ),
    "C": (
        "The map lists 3D center-to-center distances in meters. "
        "Each key names a pair of categories and its value is the shortest center-to-center distance across their instances."
    ),
}


def build_cogmap_answer_prompt(cogmap, context, *, oracle_mode=False):
    # Keep the entire existing question, options, and answer-format instruction.
    if oracle_mode and oracle_mode != "A":
        return (
            f"[Oracle Cognitive Map]\n{cogmap}\n\n"
            f"{_ORACLE_MAP_INSTRUCTIONS[oracle_mode]}\n"
            "Use the original video and this map to answer the following question:\n\n"
            f"{context}"
        )
    return (
        f"[Cognitive Map]\n{cogmap}\n\n"
        "The map lists the available object center locations as [x, y] coordinates on a 10×10 grid.\n"
        "Use the original video and this map to answer the following question:\n\n"
        f"{context}"
    )
