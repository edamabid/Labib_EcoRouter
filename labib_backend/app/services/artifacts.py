"""Read binary artifacts only from the project, with a trusted checksum."""
from hashlib import file_digest
from pathlib import Path

import joblib
from sklearn.base import clone
from sklearn.pipeline import Pipeline

from app.config import BASE_DIR


def project_path(path: Path) -> Path:
    resolved = path.resolve()
    if not resolved.is_relative_to(BASE_DIR.parent):
        raise ValueError("Artifact path is outside the LABIB project")
    return resolved


def verified_path(path: Path, sha256: str) -> Path:
    resolved = project_path(path)
    with resolved.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != sha256:
            raise ValueError("Artifact hash differs from the project manifest")
    return resolved


def dump_pipeline(pipeline: Pipeline, path: Path) -> None:
    """Save a fitted pipeline in a form that loads on Linux, macOS and Windows.

    A pickled XGBoost booster carries the state of its random generator, written differently by each
    platform: a model trained on Linux fails on Windows with "input stream corrupted". The trees are
    therefore stored in XGBoost's own portable format, next to a pipeline with an unfitted regressor.
    """
    *steps, (name, regressor) = pipeline.steps
    trees = None
    if hasattr(regressor, "get_booster"):
        trees = bytes(regressor.get_booster().save_raw("ubj"))
        regressor = clone(regressor)
    joblib.dump({"pipeline": Pipeline([*steps, (name, regressor)]), "trees": trees}, path, compress=3)


def load_pipeline(path: Path) -> Pipeline:
    """Read a pipeline saved by dump_pipeline. Check its origin with verified_path first."""
    saved = joblib.load(path)
    if saved["trees"] is not None:
        saved["pipeline"].steps[-1][1].load_model(bytearray(saved["trees"]))
    return saved["pipeline"]
