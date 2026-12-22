"""Shared text handling for VSI-Bench prompts and answers."""

import re


OPTION_LABELS = "ABCD"
CANDIDATE_ORDERS = ("ABCD", "BDAC", "DCBA", "CADB")
CANDIDATE_ORDER_ENV = "VSIBENCH_CANDIDATE_ORDER"
REFERENCE_FIRST_ENV = "VSIBENCH_REFERENCE_FIRST"

OBJ_REL_DISTANCE_TEMPLATE = (
    "Measuring from the closest point of each object, which of these objects "
    "({choice_a}, {choice_b}, {choice_c}, {choice_d}) is the closest to the {category}?"
)

_CANDIDATE_FIELDS = ("choice_a", "choice_b", "choice_c", "choice_d")
_distance_pattern = re.escape(OBJ_REL_DISTANCE_TEMPLATE)
for _field in (*_CANDIDATE_FIELDS, "category"):
    _capture = r".+?" if _field == "category" else r"[^,]+?"
    _distance_pattern = _distance_pattern.replace(re.escape("{" + _field + "}"), f"(?P<{_field}>{_capture})")
# Accept formatting whitespace without stripping punctuation inside object names.
_distance_pattern = _distance_pattern.replace(r"\ ", r"\s+").replace(r",\s+", r",\s*")
_DISTANCE_PATTERN = re.compile(r"\s*" + _distance_pattern + r"\s*")


def match_relative_distance_question(question):
    return _DISTANCE_PATTERN.fullmatch(question)


def format_reference_first_question(question):
    """Put the reference before the candidates in a Relative Distance question."""
    match = match_relative_distance_question(question)
    if match is None:
        raise ValueError("Cannot find the reference and candidates in the VSI-Bench Relative Distance question")
    reference = match["category"].strip()
    candidates = ", ".join(match[field].strip() for field in _CANDIDATE_FIELDS)
    return (
        "Measuring from the closest point of each object, "
        f"which is the closest to the {reference} among these objects ({candidates})?"
    )


def reorder_relative_distance_question(doc, order):
    """Reorder candidate mentions while preserving the question's other text."""
    if order not in CANDIDATE_ORDERS:
        raise ValueError(f"{CANDIDATE_ORDER_ENV} must be one of {', '.join(CANDIDATE_ORDERS)}")

    question = doc["question"]
    match = match_relative_distance_question(question)
    if match is None:
        raise ValueError(f"Cannot find the Relative Distance candidate list in question {doc.get('id')}")

    candidates = {label: match.group(field).strip() for label, field in zip(OPTION_LABELS, _CANDIDATE_FIELDS)}
    options = [option.partition(".") for option in doc["options"]]
    labeled_objects = {label.strip(): obj.strip() for label, separator, obj in options if separator}
    if (
        len(options) != len(OPTION_LABELS)
        or labeled_objects != candidates
        or "" in candidates.values()
        or len(set(candidates.values())) != len(OPTION_LABELS)
    ):
        raise ValueError(f"The Relative Distance candidate list and option labels disagree in question {doc.get('id')}")

    parts = []
    previous_end = 0
    for field, label in zip(_CANDIDATE_FIELDS, order):
        original = match.group(field)
        start = match.start(field) + len(original) - len(original.lstrip())
        end = start + len(original.strip())
        parts.extend((question[previous_end:start], candidates[label]))
        previous_end = end
    parts.append(question[previous_end:])
    return "".join(parts)


def fuzzy_matching(pred):
    return pred.split(" ")[0].rstrip(".").strip()
