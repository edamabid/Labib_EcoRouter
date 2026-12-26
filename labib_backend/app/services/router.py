"""Orchestration complète d'une requête :
analyse → décision (local / datacenter + modèle) → exécution (avec mesure GPU en local)
→ Quality Guardian (escalade éventuelle) → impact → comparaison avec la référence.
"""
from collections.abc import Callable

from app.config import settings
from app.services import catalog, classification, decision, impact
from app.services.analysis import analyze_prompt
from app.services.measure import GpuEnergyMeter
from app.services.providers import (ProviderError, freetoken_available, list_ollama_models, run_cloud,
                                    run_freetoken, run_ollama)
from app.services.quality import check_response

MAX_TOKENS_MARGIN = 1.5   # on laisse 50 % de marge au-delà de la longueur attendue
# Chez un modèle à raisonnement, la limite compte aussi les tokens cachés : trop basse, elle donne une réponse vide.
# Réserve conseillée par OpenAI : https://developers.openai.com/api/docs/guides/reasoning
REASONING_TOKENS = 25_000
# Au-delà, l'énergie mesurée est surtout celle du chargement du modèle, pas de la réponse.
MAX_LOAD_S = 0.5


async def local_status(requested_model: str | None = None) -> dict:
    """Moteur local disponible et modèle à utiliser."""
    if settings.local_engine == "freetoken":
        ready = await freetoken_available()
        return {"engine": "freetoken", "ready": ready and bool(settings.freetoken_model),
                "model": settings.freetoken_model or None, "installed": []}
    installed = await list_ollama_models()
    wanted = (requested_model or settings.ollama_default_model).removesuffix(":latest")
    model = next((m for m in installed if m.removesuffix(":latest") == wanted), None)
    if installed and model is None:
        # préférer un modèle installé qui existe dans le dataset
        model = next((m for m in installed if settings.local_variant(m)), installed[0])
    return {"engine": "ollama", "ready": bool(installed), "model": model, "installed": installed}


async def _run_cloud_target(target: dict, prompt: str, max_tokens: int) -> dict:
    if target["reasoning_effort"] or target["profile"]["is_reasoning"]:
        max_tokens += REASONING_TOKENS
    return await run_cloud(prompt, target["provider_model"], target["reasoning_effort"], max_tokens)


async def _execute(target: dict, prompt: str, max_tokens: int) -> tuple[dict, dict | None]:
    """Exécute la requête ; en local, mesure l'énergie du GPU pendant l'appel."""
    if target["mode"] == "local":
        async with GpuEnergyMeter() as meter:
            stream = meter.enabled and target["profile"].get("proxy") == "light_cluster_median"
            if target["engine"] == "freetoken":
                out = await run_freetoken(prompt, max_tokens, stream=stream)
            else:
                out = await run_ollama(prompt, target["provider_model"], max_tokens, stream=stream)
        return out, meter.result()
    return await _run_cloud_target(target, prompt, max_tokens), None


def _routing_details(target: dict) -> dict:
    profile = target["profile"]
    local = target["mode"] == "local"
    selection_cluster = catalog.LIGHT_CLUSTER if local else profile["cluster_id"]
    return {
        **catalog.cluster_details(profile["cluster_id"] or selection_cluster),
        "tier": catalog.CLUSTER_TIERS.get(selection_cluster), "selection_cluster_id": selection_cluster,
        "execution_mode": target["mode"], "engine": target["engine"], "model": target["provider_model"],
        "reasoning_effort": target["reasoning_effort"], "catalog_variant": profile["variant"],
        "host": profile["host"], "profile_scores": profile["scores"],
    }


def _classify_measurement(routing: dict, measured: dict | None, output: dict, reasons: list[str]) -> None:
    if not measured:
        return
    if output.get("load_s", 0) > MAX_LOAD_S:
        reasons.append("The local model was still loading: the next answer will classify it.")
        return
    energy, ttft, throughput = measured["energy_wh"], output.get("ttft_s"), output.get("tokens_per_s")
    if not all(value is not None and value > 0 for value in (energy, ttft, throughput)):
        reasons.append("Measured local model requires first-token latency and token throughput to classify.")
        return
    # Le clustering compare des réponses de 1 000 tokens. À puissance constante, l'énergie suit la durée.
    duration = ttft + output["completion_tokens"] / throughput
    energy *= (ttft + classification.REFERENCE_TOKENS / throughput) / duration
    classified = classification.classify(energy, None, ttft, throughput)
    if classified:
        routing.update(cluster_id=classified["cluster_id"], cluster_label=classified["cluster_label"],
                       cluster_classification=classified)
        reasons.append(f"Classified the local measurement as {classified['cluster_id']} ({classified['tier']}), "
                       f"using the light cluster's median intelligence index ({classified['intelligence_index_used']}).")
    else:
        reasons.append("The trained clustering export is unavailable for measurement classification.")


async def route_prompt(payload, on_selection: Callable[[dict], None] | None = None) -> dict:
    analysis = analyze_prompt(payload.prompt, payload.task_type, payload.reply_length)
    local = await local_status(payload.local_model)
    cloud_ready = bool(settings.cloud_api_key)
    d = decision.decide(analysis, payload.execution_preference, payload.priority, local, cloud_ready)
    target = d["target"]
    max_tokens = int(analysis["expected_tokens"] * MAX_TOKENS_MARGIN)

    result = {
        "analysis": analysis,
        "routing": None, "answer": None, "executed": False,
        "quality_guardian": None, "environmental_impact": None, "latency_ms": None,
        "availability": {"local_engine": local["engine"], "local_ready": local["ready"], "local_model": local["model"],
                         "cloud_ready": cloud_ready},
    }
    base = d["baseline"]
    result["baseline"] = impact.for_profile(base, "dataset_profile") | {"model": base["variant"]} if base else None
    result["decision"] = {
        "reasons": d["reasons"], "eligible_models": d["eligible_count"],
        "ideal_model": _brief(d["ideal"], analysis), "alternatives": [_brief(p, analysis) for p in d["alternatives"]],
        "allowed_clusters": d["allowed_clusters"], "searched_clusters": d["searched_clusters"],
        "cluster_widened": d["cluster_widened"],
    }

    if not target:
        if payload.execution_preference == "local" and not local["ready"]:
            raise ProviderError("Local mode requested, but no local engine is available (start Ollama or FreeToken).")
        if payload.execution_preference == "cloud" and not cloud_ready:
            raise ProviderError("Cloud mode requested, but CLOUD_API_KEY is not configured.")
        result["routing"] = {**catalog.cluster_details(None),
                             "execution_mode": "none", "note": "No engine available: decision only (dry run)."}
        return result

    profile = target["profile"]
    result["routing"] = {**_routing_details(target), "fallback_used": False}
    if payload.dry_run:
        result["environmental_impact"] = (impact.for_local(profile, None) if target["mode"] == "local"
                                          else impact.for_profile(profile, "dataset_profile"))
        return _with_savings(result)

    if on_selection is not None:
        on_selection(result["routing"].copy())
    out, measured = await _execute(target, payload.prompt, max_tokens)
    if target["mode"] == "local" and profile.get("proxy") == "light_cluster_median":
        _classify_measurement(result["routing"], measured, out, d["reasons"])
    env = impact.for_local(profile, measured) if target["mode"] == "local" else impact.for_profile(profile, "dataset_profile")
    quality = check_response(payload.prompt, out["text"], analysis["task_type"], payload.quality_threshold, out["truncated"])
    latency = out["latency_ms"]

    # Escalade unique vers un modèle cloud plus fort si la réponse échoue aux contrôles
    esc = d["escalation"] if not quality["passed"] and payload.allow_fallback and cloud_ready else None
    retry = None
    if esc:
        try:
            retry = await _run_cloud_target(esc, payload.prompt, max_tokens)
        except ProviderError as exc:
            d["reasons"].append(f"Quality Guardian could not escalate to {esc['profile']['variant']}: {exc} "
                                "Keeping the first answer.")
    if retry:
        out, esc_profile = retry, esc["profile"]
        first_attempt = {**result["routing"], "quality": quality, "impact": env}
        env = impact.add(env, impact.for_profile(esc_profile, "dataset_profile"))
        quality = check_response(payload.prompt, out["text"], analysis["task_type"], payload.quality_threshold, out["truncated"])
        latency += out["latency_ms"]
        result["routing"] = {**_routing_details(esc), "fallback_used": True, "first_attempt": first_attempt}
        if esc_profile["cluster_id"] not in d["searched_clusters"]:
            d["searched_clusters"].append(esc_profile["cluster_id"])
            result["decision"]["cluster_widened"] = True
            d["reasons"].append(f"Cluster search widened to {esc_profile['cluster_id']} for the quality retry.")
        d["reasons"].append(f"Quality Guardian escalated to {esc_profile['variant']} ({esc_profile['cluster_id']}, "
                            f"{esc_profile['tier']}) after the first answer fell below its threshold.")

    result.update({"answer": out["text"], "executed": True, "quality_guardian": quality,
                   "environmental_impact": env, "latency_ms": round(latency, 1),
                   "completion_tokens": out["completion_tokens"], "truncated": out["truncated"]})
    return _with_savings(result)


def _brief(p: dict | None, analysis: dict) -> dict | None:
    if not p:
        return None
    return {"variant": p["variant"], "host": p["host"], **catalog.cluster_details(p["cluster_id"]),
            "energy_wh": p["energy_wh"], "carbon_g": p["carbon_g"], "water_ml": p["water_ml"],
            "score": p["scores"].get(analysis["metric_key"]), "ttft_s": p["ttft_s"], "source": p["source"]}


def _with_savings(result: dict) -> dict:
    env, base = result.get("environmental_impact"), result.get("baseline")
    if env and base and base["carbon_g"]:
        result["savings_vs_baseline_pct"] = {
            k: round((1 - env[k] / base[k]) * 100, 1) if base[k] else None for k in ("energy_wh", "carbon_g", "water_ml")
        }
    return result
