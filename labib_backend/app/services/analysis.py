"""Analyse du prompt : type de tâche, complexité (0-100), longueur de réponse attendue, barre de qualité.

Heuristique transparente (français + anglais), identique à celle du frontend.
Ce n'est pas un classifieur entraîné : chaque décision est expliquée par des « signaux ».
"""
import re

from app.config import settings
from app.services import catalog


def _cue(pattern: str) -> re.Pattern:
    """Cherche des mots entiers : sinon « api » serait trouvé dans « capital » et « prove » dans « improve »."""
    return re.compile(rf"(?<!\w)(?:{pattern})(?!\w)", re.I)


# Ces motifs sont recopiés dans frontend/script.js (section 4) : modifier les deux ensemble.
TASK_CUES = {
    "coding": _cue(r"cod(?:e|es|er|ing)|python|javascript|bugs?|d[eé]bug\w*|fonctions?|functions?|algorithm\w*|\w*sql\w*|apis?"),
    "summarization": _cue(r"résum\w+|resume[rz]?|summar\w+|synthèses?|tl;dr"),
    "translation": _cue(r"tradui\w+|traductions?|translat\w+|en anglais|en français|in english|in french"),
    "reasoning": _cue(r"démontre\w*|prouve\w*|prove[sn]?|proofs?|pourquoi|why|théorèmes?|theorems?|raisonne\w*|derive[sd]?"),
    "classification": _cue(r"class(?:e|er|ez|if[iy]\w*)|cat[eé]gori[sz]\w+|sentiments?"),
}
# Base de complexité par type de tâche et benchmark de qualité associé
TASKS = {
    "general": (15, "ifb"), "coding": (35, "code"), "summarization": (10, "ifb"),
    "translation": (8, "ifb"), "reasoning": (40, "sci"), "classification": (10, "ifb"),
}
REASON_CUES = [_cue(p) for p in (
    r"why", r"pourquoi", r"explain\w*", r"expliqu\w+", r"prove[sn]?|proofs?", r"prouve\w*", r"démontre\w*", r"derive[sd]?",
    r"analy\w+", r"compare\w*", r"optimi[sz][aeéi]\w*", r"d[eé]bug\w*", r"step by step", r"étape par étape", r"trade-?offs?",
    r"architectures?", r"design(?:s|ed|ers?|ing)?", r"strateg(?:y|ies)", r"stratégies?", r"algorithm\w*", r"edge cases?",
    r"complexity", r"complexité", r"too slow", r"performances?", r"evaluat\w+", r"évalue\w*")]
SIMPLE_CUES = [_cue(p) for p in (
    r"typos?", r"fautes?", r"corrige\w*", r"translat\w+", r"tradui\w+", r"rephras\w+", r"reformul\w+", r"rewrit\w+",
    r"summar\w+", r"résum\w+", r"bullets?", r"list(?:e|es|er|ez)?", r"define", r"définis\w*", r"correct\w*", r"spell\w*",
    r"shorten\w*", r"raccourci\w*")]
RE_CODE = re.compile(
    r"```|=>|\bdef\s+\w+\s*\(|\bfunction\s*\w*\s*\(|\bclass\s+[A-Z_]\w*\s*(?:[:({]|extends\b)|^[ \t]*return\b|"
    r"\bSELECT\b|\bselect\s+\*|^[ \t]*import\s+[\w{*'\"]|\bfrom\s+[\w.]+\s+import\b|[)\]}\"'\d];[ \t\r]*$|"
    r"\{[^{};:=]*[;:=][^{}]*\}", re.M)
RE_MATH = _cue(
    r"theorems?|théorèmes?|integrals?|intégrales?|derivatives?|dérivées?|equations?|équations?|matrix|matrices?|probabilit\w+|"
    r"square roots?|racines? carrées?|irrational|irrationnel\w*|prime (?:numbers?|factor\w*)|(?:is|are) prime|\d+ (?:a )?prime|"
    r"nombres? premiers?|lemmas?|lemmes?")
# Calculs explicites, sans confondre « 24/7 » ou une date avec une division
RE_ARITHMETIC = re.compile(r"[∫∑√π]|(?<!\d)\d+\s*[\^*×÷=]\s*\d|(?<![\d/])\d+\s+/\s+\d|(?<![\d/])\d+/\d+\s*[+*×=^]")
RE_SHORT = _cue(r"bullets?|brief|short|bref|courte?s?|une phrase|one sentence|tl;?dr|en \d+ (?:mots|phrases|points)|"
                r"in \d+ (?:words|sentences|bullets?|points?)")
RE_LONG = _cue(r"detailed|détaillée?s?|in[- ]depth|en profondeur|comprehensive|complete guide|compl(?:et|ète)s?|step by step|"
               r"étape par étape")
# Un article ou un rapport est long à écrire, mais c'est le texte de départ quand on demande de le résumer
RE_LONG_FORMAT = _cue(r"essay|essai|article|report|rapport")
SHORT_TASKS = ("summarization", "translation", "classification")


def detect_task(text: str) -> str:
    if "```" in text:
        return "coding"
    return next((task for task, cue in TASK_CUES.items() if cue.search(text)), "general")


def _hits(cues: list[re.Pattern], text: str) -> list[str]:
    return [found.group().lower() for cue in cues if (found := cue.search(text))]


def analyze_prompt(prompt: str, requested_task: str = "auto", reply_length: str = "auto") -> dict:
    text = prompt.strip()
    task = detect_task(text) if requested_task == "auto" else requested_task
    base, metric = TASKS.get(task, TASKS["general"])
    words = len(re.findall(r"\w+", text, flags=re.UNICODE))
    signals = [f"{task} task (base {base})"]
    score = base + min(20, words / 15)
    if words > 60:
        signals.append(f"long input ({words} words)")
    if RE_CODE.search(text):
        score += 15; signals.append("contains code")
    if RE_MATH.search(text) or RE_ARITHMETIC.search(text):
        score += 12; signals.append("maths / formal reasoning")
    reason_hits = _hits(REASON_CUES, text)
    score += min(24, 8 * len(reason_hits))
    if reason_hits:
        signals.append("reasoning cues: " + ", ".join(reason_hits[:3]))
    if text.count("?") > 1:
        score += 5; signals.append("several questions")
    simple_hits = _hits(SIMPLE_CUES, text)
    score -= min(20, 10 * len(simple_hits))
    if simple_hits:
        signals.append("simple-task cues: " + ", ".join(simple_hits[:3]))
    score = int(max(0, min(100, round(score))))
    complexity = "low" if score < 35 else ("medium" if score < 62 else "high")

    # Longueur de réponse attendue → catégorie du dataset
    if reply_length != "auto":
        expected = int(reply_length)
    elif RE_SHORT.search(text):
        expected = 300
    elif RE_LONG.search(text) or (task not in SHORT_TASKS and RE_LONG_FORMAT.search(re.sub("par rapport", "", text, flags=re.I))):
        expected = 1500
    elif task in SHORT_TASKS and words < 400:
        expected = 300
    elif task == "general" and complexity == "low":
        expected = 300
    elif complexity == "high":
        expected = 1500
    else:
        expected = 1000
    expected = catalog.nearest_length(expected)

    # Barre de qualité : % du meilleur score disponible sur le benchmark de la tâche
    pct = settings.quality_threshold_pct if complexity == "high" else (max(0.0, settings.quality_threshold_pct - 20) if complexity == "medium" else 0.0)
    best = catalog.best_score(metric, expected)
    required = round(pct / 100 * best, 1)

    return {
        "task_type": task, "complexity": complexity, "complexity_score": score, "signals": signals,
        "prompt_word_count": words, "expected_tokens": expected, "quality_metric": catalog.METRICS[metric],
        "metric_key": metric, "required_score": required, "required_pct": pct, "best_available_score": best,
        "analysis_method": "heuristic_rules",
        "note": "Heuristic analysis (not a trained classifier); every decision is explained by its signals.",
    }
