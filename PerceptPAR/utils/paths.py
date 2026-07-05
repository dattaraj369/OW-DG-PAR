"""Resolve dataset and config paths with fallbacks."""

import os

DEFAULT_DATASET_CANDIDATES = [
    os.environ.get("MSP60K_PATH"),
    os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "msp60k"),
    "/users/student/pg/pg23/vaibhav.rathore/dattaraj/msp60k",
]


def resolve_dataset_path(explicit_path=None):
    if explicit_path and os.path.isdir(explicit_path):
        csv_path = os.path.join(explicit_path, "msp60k_split.csv")
        if os.path.isfile(csv_path):
            return explicit_path

    for candidate in DEFAULT_DATASET_CANDIDATES:
        if not candidate:
            continue
        csv_path = os.path.join(candidate, "msp60k_split.csv")
        if os.path.isfile(csv_path):
            return candidate

    return explicit_path or DEFAULT_DATASET_CANDIDATES[1]


def resolve_class_split_path(dataset_path, explicit_path=None):
    if explicit_path and os.path.isfile(explicit_path):
        return explicit_path

    env_path = os.environ.get("PERCEPTPAR_CLASS_SPLIT")
    if env_path and os.path.isfile(env_path):
        return env_path

    bundled = os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
        "configs",
        "class_split.json",
    )
    if os.path.isfile(bundled):
        return bundled

    return os.path.join(dataset_path, "class_split.json")
