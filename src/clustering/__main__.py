"""Rebuild the clustering, its figures and the files read by the API.

Run it from the project root: python -m src.clustering
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from .cluster_analysis import CLUSTER, MIN_MARGIN, STATUS, check_placement_without_index, export_results, routing_tables, sha256
from .clustering import compare_feature_sets
from .plots import create_figures
from .preprocessing import (
    CORE, FILES, REFERENCE, REPRESENTATIVE, SCENARIO, aggregate_profiles, audit_inputs, harmonize_intelligence,
    prepare_snapshots, query_length_effect,
)
from .simulation import SIMULATION_FILE, refresh_simulation

ROOT = Path(__file__).resolve().parents[2]


def main():
    print("Reading the cleaned dataset", flush=True)
    rows, *_ = audit_inputs(ROOT)
    snapshots, _ = prepare_snapshots(rows)
    snapshots, conversion = harmonize_intelligence(snapshots)
    profiles = aggregate_profiles(snapshots)
    medium = profiles.loc[profiles[SCENARIO].eq(REFERENCE)].copy()
    reference = medium.loc[medium[REPRESENTATIVE]].dropna(subset=CORE).copy()

    print(f"Comparing the partitions of {len(reference)} deployments, about one minute", flush=True)
    metrics, selected = compare_feature_sets(reference)
    tables, label_map = routing_tables(profiles, medium, reference, metrics, selected)
    row = metrics.loc[metrics["selected"]].iloc[0]
    print(f"Selected {row['candidate']}: silhouette {row['silhouette']:.3f}, mean refit ARI {row['stability_mean_ari']:.3f}")
    placement = check_placement_without_index(reference, selected)
    clear = placement.loc[placement["cluster_margin"].ge(MIN_MARGIN), "same_cluster"]
    print(f"Placement without an index: {clear.sum()} of {len(clear)} clear cases recover the right cluster")
    assignments = tables["cluster_assignments"]
    groups = assignments.groupby(assignments[CLUSTER].fillna("unassigned"))[STATUS]
    print(groups.value_counts().unstack(fill_value=0).rename_axis(columns=None).to_string())

    figures = create_figures(ROOT / "figures", tables, selected, label_map, query_length_effect(snapshots), conversion)
    files = export_results(ROOT, tables, selected, label_map, reference, sha256(ROOT / FILES["clean"]), conversion)
    files.append(refresh_simulation(ROOT / SIMULATION_FILE, tables["model_profiles"]))
    print(f"Wrote {len(files)} files and {len(figures)} figures. Restart the API to load them.")


if __name__ == "__main__":
    main()
