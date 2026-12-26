"""Build comparable model-scenario profiles from the exploratory notebook's exports."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, RobustScaler


VARIANT = "Model Variant"
SCENARIO = "Query Length Category"
TOKENS = "Query Length"
DATE = "Snapshot Date"
ENERGY = "Mean Combined Energy (Wh)"
CARBON = "Mean Combined Carbon (gCO2e)"
WATER = "Mean Combined Water (Site & Source, mL)"
INTELLIGENCE = "Artificial Analysis Intelligence Index"
LATENCY = "First Answer Token (s)"
THROUGHPUT = "Median Tokens/s"
CIF = "CIF"
WATER_INTENSITY = "Water Intensity (mL/Wh)"
WATER_SITE = "Mean Combined Water (Site, mL)"
WATER_SOURCE = "Mean Combined Water (Source, mL)"
STALE = "flag_stale_measure"
IMPUTED = "flag_env_imputed"
SPIKES = ["flag_energy_spike", "flag_throughput_spike"]
REFERENCE = "Medium"
INDEX_SOURCE = "Intelligence Index Source"
REPRESENTATIVE = "deployment_representative"
KEY = [VARIANT, SCENARIO]
DAY_KEY = [*KEY, DATE]
STABLE_METADATA = [
    "Model", "API ID", "Company", "Host", "Hardware", "Size", "Context Window Tokens", "Is Reasoning",
]
DEPLOYMENT = ["Model", "API ID", "Host"]
# Version 4.0 of the Artificial Analysis index replaced several tests in January 2026 and lowered every score:
# the best models went from about 70 to about 50. A day-to-day ratio below SCALE_DROP marks the change.
SCALE_CHANGE = pd.Timestamp("2026-01-07")
SCALE_DROP = 0.75
BENCHMARKS = [
    INTELLIGENCE, "AA-LCR (Long Context Reasoning)", "IFBench (Instruction Following)",
    "LiveCodeBench (Coding)", "SciCode (Coding)", "GPQA Diamond (Scientific Reasoning)",
    "Humanity's Last Exam (Reasoning & Knowledge)", "MMLU-Pro (Reasoning & Knowledge)",
    "MMMU-Pro (Visual Reasoning)", "Terminal-Bench Hard (Agentic Coding & Terminal Use)",
    "AIME 2025 (Competition Math)", "GDPval-AA", "τ²-Bench Telecom (Agentic Tool Use)",
    "AA-Omniscience Index", "AA-Omniscience Accuracy", "AA-Omniscience Non-Hallucination Rate",
    "AIME 2024 (Competition Math)", "APEX-Agents-AA", "CritPt (Physics Reasoning)",
    "HumanEval (Coding)", "Math 500 (Competition Math)",
]
INFERENCE = [LATENCY, THROUGHPUT, "P95 First Chunk (s)", "P5 Tokens/s"]
ENVIRONMENT = [ENERGY, CARBON, WATER, WATER_SITE, WATER_SOURCE, CIF, WATER_INTENSITY]
INFRASTRUCTURE = ["PUE", "WUE (Site)", "WUE (Source)"]
PROFILE_VALUES = [*ENVIRONMENT, *INFERENCE, *INFRASTRUCTURE, *BENCHMARKS]
CORE = [ENERGY, INTELLIGENCE, LATENCY, THROUGHPUT]
FEATURE_SETS = {
    "energy_quality_inference": CORE,
    "energy_inference": [ENERGY, LATENCY, THROUGHPUT],
    "energy_quality_inference_intensities": [*CORE, CIF, WATER_INTENSITY],
}
PRIMARY = next(iter(FEATURE_SETS))
FILES = {
    "raw": Path("Data/master_environmental_dataset.csv"),
    "clean": Path("outputs/environmental_dataset_clean.csv"),
    "ml_ready": Path("outputs/environmental_dataset_ml_ready.csv"),
    "dictionary": Path("outputs/data_dictionary.csv"),
}


def audit_inputs(root: Path):
    """Read each input once and reconcile the exports with the data dictionary.

    The raw file is not distributed with the project. The clustering starts from the cleaned export,
    so the checks on the raw file are left out when it is absent.
    """
    raw_file = root / FILES["raw"]
    raw = pd.read_csv(raw_file, low_memory=False) if raw_file.is_file() else None
    clean = pd.read_csv(root / FILES["clean"], low_memory=False)
    ml = pd.read_csv(root / FILES["ml_ready"], low_memory=False)
    dictionary = pd.read_csv(root / FILES["dictionary"])
    required = {*DAY_KEY, TOKENS, *STABLE_METADATA, *PROFILE_VALUES, STALE, IMPUTED, *SPIKES}
    if missing := required.difference(clean):
        raise ValueError(f"Clean export is missing columns: {sorted(missing)}")
    if list(dictionary["colonne"]) != clean.columns.tolist():
        raise ValueError("Data dictionary does not match the cleaned export.")

    raw_key = ["SnapshotDate", "Model", "API ID", "Host", "length"]
    clean_key = [DATE, "Model", "API ID", "Host", SCENARIO]
    common = [DATE, VARIANT, TOKENS, INTELLIGENCE, ENERGY, CARBON, WATER]
    inputs = [("clean", clean, DAY_KEY), ("ml_ready", ml, [DATE, VARIANT, TOKENS])]
    links = {
        "clean repeated keys without variant": int(clean.duplicated(clean_key).sum()),
        "ML-ready matches clean on shared identifiers and primary targets": clean[common].equals(ml[common]),
        "raw file available": raw is not None,
    }
    if raw is not None:
        inputs.insert(0, ("raw", raw, raw_key))
        links |= {
            "raw repeated keys before variant split": int(raw.duplicated(raw_key).sum()),
            "raw '--' cells": int(raw.eq("--").sum().sum()),
        }
    summary = pd.DataFrame([
        {
            "input": FILES[name].as_posix(), "rows": len(frame), "columns": frame.shape[1],
            "exact_duplicate_rows": int(frame.duplicated().sum()),
            "missing_cells": int(frame.isna().sum().sum()),
            "duplicate_snapshot_keys": int(frame.duplicated(keys).sum()),
        }
        for name, frame, keys in inputs
    ])
    linkage = pd.Series(links, name="value")
    missing = dictionary.copy()
    missing["missing_rows"] = missing["colonne"].map(clean.isna().sum())
    missing["missing_pct"] = missing["missing_rows"] / len(clean) * 100
    missing = missing.sort_values(["missing_rows", "colonne"], ascending=[False, True])
    columns = [*DAY_KEY, TOKENS, *STABLE_METADATA, *PROFILE_VALUES, STALE, IMPUTED, *SPIKES]
    snapshots = clean[columns].copy()
    snapshots[DATE] = pd.to_datetime(snapshots[DATE], errors="raise")
    return snapshots, summary, linkage, missing


def prepare_snapshots(snapshots: pd.DataFrame):
    """Validate identity and use missing values to represent invalid numeric inputs."""
    frame = snapshots.drop_duplicates().copy()
    if frame[DAY_KEY + STABLE_METADATA + [TOKENS]].isna().any().any():
        raise ValueError("Missing required snapshot identity or metadata.")
    if frame.duplicated(DAY_KEY).any():
        raise ValueError("Multiple different rows share a model, scenario and day.")
    if frame.groupby(VARIANT)[STABLE_METADATA].nunique().gt(1).any().any():
        raise ValueError("Deployment metadata changed within a model variant.")
    if frame.groupby(SCENARIO)[TOKENS].nunique().gt(1).any():
        raise ValueError("Query length category has multiple token counts.")
    flags = [STALE, IMPUTED, *SPIKES]
    if not frame[flags].isin([0, 1]).all().all():
        raise ValueError("Expected binary quality flags in the cleaned export.")

    values = frame[PROFILE_VALUES].astype(float)
    invalid = ~np.isfinite(values) & values.notna()
    positive = [ENERGY, *INFERENCE, CIF, WATER_INTENSITY]
    nonnegative = [CARBON, WATER, WATER_SITE, WATER_SOURCE, "WUE (Site)", "WUE (Source)"]
    invalid[positive] |= values[positive].le(0)
    invalid[nonnegative] |= values[nonnegative].lt(0)
    invalid["PUE"] |= values["PUE"].lt(1)
    invalid[INTELLIGENCE] |= values[INTELLIGENCE].lt(0)
    frame[PROFILE_VALUES] = values.mask(invalid)
    return frame, invalid.sum().rename("invalid_rows")


@dataclass(frozen=True)
class IndexConversion:
    """Scores of every variant on the current index scale, with the curve used for retired variants."""

    scores: pd.DataFrame
    curve: np.polynomial.Polynomial
    errors: pd.Series


def latest_scores(frame):
    """Read the last score each variant received on the old and on the current scale of the index."""
    daily = frame.dropna(subset=[INTELLIGENCE]).groupby([VARIANT, DATE])[INTELLIGENCE].max()
    rows = {}
    for variant, scores in daily.groupby(level=VARIANT):
        scores = scores.droplevel(VARIANT)
        changes = scores.index[scores.div(scores.shift()).lt(SCALE_DROP)]
        if len(changes) > 1:
            raise ValueError(f"The index of {variant} changed scale more than once.")
        if len(changes):
            old, current = scores[scores.index < changes[0]], scores[scores.index >= changes[0]]
        elif scores.index[-1] < SCALE_CHANGE:
            old, current = scores, scores.iloc[:0]
        else:
            old, current = scores.iloc[:0], scores
        rows[variant] = {name: part.iloc[-1] if len(part) else np.nan for name, part in (("old", old), ("current", current))}
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis(VARIANT)


def harmonize_intelligence(frame):
    """Express every Intelligence Index on the current scale.

    Variants scored on both scales calibrate the conversion. Variants retired before the change receive
    a converted score, rounded like the published ones. The errors are leave-one-out, in index points.
    """
    scores = latest_scores(frame)
    bridge = scores.dropna()
    if len(bridge) < 10:
        raise ValueError("Too few variants were scored on both index scales to convert the old one.")

    def fit(rows):
        return np.polynomial.Polynomial.fit(rows["old"], rows["current"], 2)

    curve = fit(bridge)
    steps = np.linspace(scores["old"].min(), scores["old"].max(), 200)
    if not (np.diff(curve(steps)) > 0).all():
        raise ValueError("The index conversion does not preserve the order of the scores.")
    errors = pd.Series({
        variant: fit(bridge.drop(variant))(row["old"]) - row["current"] for variant, row in bridge.iterrows()
    }, name="error")
    published = scores["current"].notna()
    scores[INTELLIGENCE] = scores["current"].where(published, curve(scores["old"]).round())
    scores[INDEX_SOURCE] = np.where(published, "published", "converted")
    known = frame[INTELLIGENCE].notna()
    harmonized = frame.assign(**{
        INTELLIGENCE: frame[VARIANT].map(scores[INTELLIGENCE]).where(known),
        INDEX_SOURCE: frame[VARIANT].map(scores[INDEX_SOURCE]),
    })
    return harmonized, IndexConversion(scores, curve, errors)


def retained_snapshots(frame, *, include_stale=False):
    """Select eligible source observations using the upstream quality flags."""
    keep = frame[IMPUTED].eq(0)
    if not include_stale:
        keep &= frame[STALE].eq(0)
    return frame.loc[keep]


def mark_representatives(profiles):
    """Flag one variant per deployment, so that successive revisions of an endpoint count once.

    The representative has every clustering feature when possible, then the most retained days.
    """
    reference = profiles.loc[profiles[SCENARIO].eq(REFERENCE)]
    ordered = reference.assign(complete=reference[CORE].notna().all(axis=1)).sort_values(
        ["complete", "retained_days", "last_retained_date", VARIANT], ascending=[False, False, False, True],
    )
    chosen = ordered.drop_duplicates(DEPLOYMENT)[VARIANT]
    return profiles.assign(**{REPRESENTATIVE: profiles[VARIANT].isin(chosen)})


def aggregate_profiles(frame, *, include_stale=False):
    """Give retained days equal weight within each variant and scenario.

    The frame comes from harmonize_intelligence, which puts the index on a single scale.
    """
    kept = retained_snapshots(frame, include_stale=include_stale)
    original = frame.groupby(KEY, sort=True)
    groups = kept.groupby(KEY, sort=True)
    profiles = original[[TOKENS, *STABLE_METADATA, INDEX_SOURCE]].first()
    profiles = profiles.join(groups[PROFILE_VALUES].median())
    profiles = profiles.join(original.agg(
        source_days=(DATE, "size"),
        latest_snapshot_date=(DATE, "max"),
        upstream_stale_days=(STALE, "sum"),
        upstream_imputed_days=(IMPUTED, "sum"),
    ))
    profiles = profiles.join(groups.agg(
        retained_days=(DATE, "size"),
        first_retained_date=(DATE, "min"),
        last_retained_date=(DATE, "max"),
        intelligence_days=(INTELLIGENCE, "count"),
        retained_energy_spikes=(SPIKES[0], "sum"),
        retained_throughput_spikes=(SPIKES[1], "sum"),
    ))
    complete = kept[CORE].notna().all(axis=1).groupby([kept[key] for key in KEY]).sum()
    profiles = profiles.join(complete.rename("complete_core_days"))
    iqr_metrics = [ENERGY, CARBON, WATER, LATENCY, THROUGHPUT]
    iqr = groups[iqr_metrics].quantile(0.75) - groups[iqr_metrics].quantile(0.25)
    profiles = profiles.join(iqr.add_suffix(" IQR"))
    count_cols = [
        "retained_days", "intelligence_days", "retained_energy_spikes",
        "retained_throughput_spikes", "complete_core_days",
    ]
    profiles[count_cols] = profiles[count_cols].fillna(0).astype(int)
    profiles["benchmark_scores_available"] = profiles[BENCHMARKS].notna().sum(axis=1)
    profiles["energy_per_1k_input_tokens_wh"] = profiles[ENERGY] * 1000 / profiles[TOKENS]
    return mark_representatives(profiles.reset_index().sort_values([TOKENS, VARIANT], ignore_index=True))


def query_length_effect(frame):
    """Compare scenarios within the same variant and day, then weight variants equally."""
    values = [ENERGY, CARBON, WATER, LATENCY, THROUGHPUT]
    kept = retained_snapshots(frame)
    ref = kept.loc[kept[SCENARIO].eq(REFERENCE), [VARIANT, DATE, *values]]
    results = []
    for (tokens, scenario), group in kept.groupby([TOKENS, SCENARIO]):
        if scenario == REFERENCE:
            continue
        pairs = group[[VARIANT, DATE, *values]].merge(
            ref, on=[VARIANT, DATE], suffixes=("", "_reference"), validate="one_to_one",
        )
        for value in values:
            denominator = pairs[f"{value}_reference"]
            ratios = pairs[value].div(denominator.where(denominator.gt(0)))
            by_variant = ratios.groupby(pairs[VARIANT]).median().dropna()
            results.append({
                SCENARIO: scenario, TOKENS: tokens, "metric": value,
                "paired_days": int(ratios.notna().sum()), "paired_models": len(by_variant),
                "median_ratio": by_variant.median(), "q25_ratio": by_variant.quantile(0.25),
                "q75_ratio": by_variant.quantile(0.75),
            })
    return pd.DataFrame(results)


def make_preprocessor(features):
    """Log-scale positive ratio variables and robust-scale all selected features."""
    logged = [feature for feature in features if feature != INTELLIGENCE]
    linear = [feature for feature in features if feature == INTELLIGENCE]
    columns = ColumnTransformer([
        ("log10", FunctionTransformer(np.log10, feature_names_out="one-to-one"), logged),
        ("linear", "passthrough", linear),
    ], verbose_feature_names_out=False)
    return make_pipeline(columns, RobustScaler())
