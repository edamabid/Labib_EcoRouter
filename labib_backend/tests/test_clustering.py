"""Clustering of the model catalog: method, published files and consumers."""
import json
import shutil
import sys
from hashlib import file_digest

import joblib
import numpy as np
import pandas as pd
import pytest

from app.config import BASE_DIR, settings
from app.services import catalog, classification

ROOT = BASE_DIR.parent
sys.path.insert(0, str(ROOT))

from src.clustering import cluster_analysis as analysis  # noqa: E402
from src.clustering import preprocessing as prep  # noqa: E402
from src.clustering.clustering import compare_feature_sets  # noqa: E402
from src.clustering.simulation import SIMULATION_FILE, refresh_simulation  # noqa: E402


def published(name):
    return pd.read_csv(ROOT / analysis.CSV_FILES[name])


@pytest.fixture(scope="module")
def run():
    """The whole pipeline on the project's dataset, with very few resamples to stay fast."""
    rows, summary, linkage, _ = prep.audit_inputs(ROOT)
    snapshots, _ = prep.prepare_snapshots(rows)
    snapshots, conversion = prep.harmonize_intelligence(snapshots)
    profiles = prep.aggregate_profiles(snapshots)
    medium = profiles[profiles[prep.SCENARIO].eq(prep.REFERENCE)].copy()
    reference = medium[medium[prep.REPRESENTATIVE]].dropna(subset=prep.CORE).copy()
    metrics, selected = compare_feature_sets(reference, resamples=3)
    return {"linkage": linkage, "conversion": conversion, "profiles": profiles, "medium": medium,
            "reference": reference, "metrics": metrics, "selected": selected}


def index_history(scores):
    """Daily index of invented variants: {name: [scores before the change], [scores after]}."""
    rows = []
    for name, (before, after) in scores.items():
        days = [*pd.date_range("2025-12-01", periods=len(before)), *pd.date_range("2026-01-07", periods=len(after))]
        rows += [{prep.VARIANT: name, prep.DATE: day, prep.INTELLIGENCE: value}
                 for day, value in zip(days, [*before, *after], strict=True)]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- Intelligence Index
def test_old_scores_are_converted_to_the_current_scale():
    both = {f"m{old}": ([old, old], [round(0.006 * old ** 2 + 0.2 * old + 4)] * 2) for old in range(10, 71, 5)}
    frame = index_history({**both, "retired": ([52, 52], []), "recent": ([], [41, 43])})
    harmonized, conversion = prep.harmonize_intelligence(frame)
    final = harmonized.groupby(prep.VARIANT)[[prep.INTELLIGENCE, prep.INDEX_SOURCE]].agg(["min", "max"])
    assert (final[prep.INTELLIGENCE]["min"] == final[prep.INTELLIGENCE]["max"]).all()    # one score per variant
    assert final.loc["recent"][prep.INTELLIGENCE, "max"] == 43 and final.loc["m70"][prep.INDEX_SOURCE, "max"] == "published"
    assert final.loc["retired"][prep.INDEX_SOURCE, "max"] == "converted"
    assert final.loc["retired"][prep.INTELLIGENCE, "max"] == pytest.approx(0.006 * 52 ** 2 + 0.2 * 52 + 4, abs=1)
    assert len(conversion.errors) == len(both) and conversion.errors.abs().max() < 1.5


def test_conversion_needs_enough_variants_scored_twice():
    with pytest.raises(ValueError, match="Too few variants"):
        prep.harmonize_intelligence(index_history({"a": ([50], [28]), "b": ([60], [36]), "c": ([40], [])}))


def test_dataset_index_changes_scale_and_the_pipeline_corrects_it(run):
    scores = run["conversion"].scores
    both = scores.dropna(subset=["old", "current"])
    assert len(both) >= 40 and (both["current"] < both["old"] * prep.SCALE_DROP).all()
    assert run["conversion"].errors.abs().mean() < 2
    index = run["profiles"].dropna(subset=[prep.INTELLIGENCE]).groupby(prep.VARIANT)[prep.INTELLIGENCE]
    assert index.nunique().eq(1).all()


# ---------------------------------------------------------------- Method
def test_a_deployment_counts_once_in_the_fit(run):
    assert not run["reference"].duplicated(prep.DEPLOYMENT).any()
    assert len(run["reference"]) < run["medium"][prep.INTELLIGENCE].notna().sum()
    duplicated = pd.concat([run["reference"], run["reference"].iloc[[0]]])
    with pytest.raises(ValueError, match="one variant per deployment"):
        compare_feature_sets(duplicated, resamples=1)


def test_hidden_index_check_supports_the_placement_threshold(run):
    checked = analysis.check_placement_without_index(run["reference"], run["selected"])
    clear = checked[checked[analysis.MARGIN].ge(analysis.MIN_MARGIN)]
    assert len(clear) > 0.8 * len(checked)
    assert clear["same_cluster"].mean() > 0.95


def test_raw_file_is_optional(run):
    assert run["linkage"]["raw file available"] == (ROOT / prep.FILES["raw"]).is_file()


# ---------------------------------------------------------------- Export
def test_one_export_updates_every_consumer(run, tmp_path):
    tables, label_map = analysis.routing_tables(
        run["profiles"], run["medium"], run["reference"], run["metrics"], run["selected"])
    files = analysis.export_results(tmp_path, tables, run["selected"], label_map, run["reference"], "0" * 64, run["conversion"])
    assert all(file.is_file() for file in files) and len(files) == 9
    assert not list((tmp_path / analysis.OUTPUTS).glob(".clustering-*"))
    hashes = json.loads((tmp_path / analysis.CHECKSUM_FILE).read_text(encoding="utf-8"))
    assert hashes == {name.name: analysis.sha256(tmp_path / name) for name in (analysis.MODEL_FILE, analysis.PREPROCESSING_FILE)}
    exported = pd.read_csv(tmp_path / analysis.CSV_FILES["cluster_assignments"])
    ranking = pd.read_csv(tmp_path / analysis.CSV_FILES["model_efficiency_ranking"])
    clusters = exported.set_index(prep.VARIANT)[analysis.CLUSTER]
    assert (ranking[analysis.CLUSTER] == ranking[prep.VARIANT].map(clusters)).all()


# ---------------------------------------------------------------- Published files
def test_published_files_come_from_the_same_run(run):
    hashes = json.loads((ROOT / analysis.CHECKSUM_FILE).read_text(encoding="utf-8"))
    assert hashes[analysis.MODEL_FILE.name] == analysis.sha256(ROOT / analysis.MODEL_FILE)
    assert hashes[analysis.PREPROCESSING_FILE.name] == analysis.sha256(ROOT / analysis.PREPROCESSING_FILE)
    bundle = joblib.load(ROOT / analysis.MODEL_FILE)
    with (ROOT / prep.FILES["clean"]).open("rb") as stream:
        assert bundle["clean_input_sha256"] == file_digest(stream, "sha256").hexdigest()
    assignments = published("cluster_assignments").set_index(prep.VARIANT)
    assert bundle["reference_variants_in_fit_order"] == run["reference"][prep.VARIANT].tolist()
    fitted = [bundle["native_to_cluster_id"][label] for label in bundle["estimator"].labels_]
    assert assignments.loc[bundle["reference_variants_in_fit_order"], analysis.CLUSTER].tolist() == fitted
    np.testing.assert_allclose(
        assignments[prep.CORE], run["medium"].set_index(prep.VARIANT).loc[assignments.index, prep.CORE], rtol=1e-9)
    for name in ("model_profiles", "model_efficiency_ranking"):
        table = published(name).dropna(subset=[analysis.CLUSTER])
        assert (table[analysis.CLUSTER] == table[prep.VARIANT].map(assignments[analysis.CLUSTER])).all()


def test_published_families_follow_the_evidence():
    rows = published("cluster_assignments")
    families = rows.groupby(prep.DEPLOYMENT)[analysis.CLUSTER]
    assert families.nunique(dropna=False).eq(1).all()                     # the revisions of a deployment stay together
    unscored = rows[rows[prep.INTELLIGENCE].isna()]
    assert len(unscored) == 20
    assert (unscored[analysis.CLUSTER].notna() == unscored[analysis.MARGIN].ge(analysis.MIN_MARGIN)).all()
    assert rows.loc[rows[prep.INTELLIGENCE].notna(), analysis.CLUSTER].notna().all()
    energy = published("cluster_profiles").query("`Query Length` == 1000")[f"median {prep.ENERGY}"]
    assert energy.is_monotonic_increasing and len(energy) == 4


def test_api_centroids_are_those_of_the_fitted_model():
    preprocessor, bundle, _ = classification.load()
    centroids = classification._centroids(preprocessor)
    for native, cluster in bundle["native_to_cluster_id"].items():
        np.testing.assert_allclose(centroids[cluster], bundle["estimator"].cluster_centers_[native])


def test_simulation_shows_the_families_of_the_api(tmp_path):
    text = (ROOT / SIMULATION_FILE).read_text(encoding="utf-8")
    data = json.loads(text[text.index("{"):].rstrip().removesuffix(";"))
    for model in data["models"]:
        profile = catalog.load()[model["name"], 1000]
        assert (model["tier"], model["aaii"]) == (profile["tier"], profile["scores"]["aaii"]), model["name"]
    for group, tier in catalog.CLUSTER_TIERS.items():
        assert data["tiers"][tier]["E"] == pytest.approx(catalog.cluster_median(group, 1000)["energy_wh"], abs=1e-3)
    shutil.copy(ROOT / SIMULATION_FILE, tmp_path)
    refresh_simulation(tmp_path / "data.js", published("model_profiles"))
    assert (tmp_path / "data.js").read_text(encoding="utf-8") == text


def test_unscored_model_has_a_family_and_no_point_on_the_plot(client):
    estimator = client.app.state.estimator
    assert estimator.family_for_variant("GPT-4o mini")["id"] == "C2"
    plotted = {point["model_variant"] for point in estimator.points}
    assert "GPT-4o mini" not in plotted and "GPT-4.1 mini" in plotted
    assert settings.cloud_map["GPT-4o mini"] and catalog.get("GPT-4o mini", 1000)["tier"] == "medium"    # routable
