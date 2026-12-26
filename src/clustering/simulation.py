"""Keep the simulation mode of the web interface in line with the clustering catalog."""

import json
from pathlib import Path

import pandas as pd

from .cluster_analysis import CLUSTER
from .preprocessing import (
    CARBON, ENERGY, INTELLIGENCE, LATENCY, REFERENCE, REPRESENTATIVE, SCENARIO, VARIANT, WATER,
)


SIMULATION_FILE = Path("frontend/data.js")
MARKER = "window.ECO_DATA = "
TIERS = {"C1": "light", "C2": "medium", "C3": "reasoning", "C4": "powerful"}
SUMMARY = {
    "E": ENERGY, "C": CARBON, "W": WATER, "TTFT": LATENCY, "Code": "LiveCodeBench (Coding)",
    "Sci": "GPQA Diamond (Scientific Reasoning)", "IF": "IFBench (Instruction Following)",
}


def refresh_simulation(file: Path, catalog):
    """Update the tier and the index of each demo model, and the medians of the tiers.

    The list of demo models and their own measurements stay as they are.
    """
    text = file.read_text(encoding="utf-8")
    start = text.index(MARKER) + len(MARKER)
    data = json.loads(text[start:].rstrip().removesuffix(";"))
    reference = catalog.loc[catalog[SCENARIO].eq(REFERENCE)].set_index(VARIANT)
    for model in data["models"]:
        row = reference.loc[model["name"]]
        if pd.isna(row[CLUSTER]):
            raise ValueError(f"The demo model {model['name']} has no cluster. Replace it in {file.name}.")
        model["tier"] = TIERS[row[CLUSTER]]
        model["aaii"] = None if pd.isna(row[INTELLIGENCE]) else float(row[INTELLIGENCE])

    groups = reference.loc[reference[REPRESENTATIVE]].groupby(CLUSTER)
    medians = groups[list(SUMMARY.values())].median().rename(columns={column: key for key, column in SUMMARY.items()})
    tiers = {
        tier: {"n": int(groups.size()[cluster]), **{key: round(float(value), 3) for key, value in medians.loc[cluster].items()}}
        for cluster, tier in TIERS.items()
    }
    # The what-if simulator merges two tiers the way the API does: the average of their medians.
    pair = tiers["medium"], tiers["reasoning"]
    tiers["mediumCombined"] = {
        "n": sum(tier["n"] for tier in pair), **{key: round(sum(tier[key] for tier in pair) / 2, 3) for key in ("E", "C", "W")},
    }
    data["tiers"] = tiers
    file.write_text(text[:start] + json.dumps(data, indent=1) + ";\n", encoding="utf-8", newline="\n")
    return file
