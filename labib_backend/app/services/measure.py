"""Mesure RÉELLE de l'énergie GPU pendant une exécution locale.

Une carte NVIDIA récente (RTX 30 et suivantes) donne sa puissance moyenne sur la dernière seconde. L'énergie est la
somme d'une moyenne par seconde, en remontant depuis la fin de la réponse. Une carte plus ancienne donne sa puissance
à l'instant du relevé : nvidia-smi la lit toutes les 0,2 s, et l'énergie est l'intégrale de la puissance sur la durée
(méthode des trapèzes).
Le compteur d'énergie des cartes récentes n'est pas utilisé : lu après un repos, il ajoute jusqu'à 100 J qui n'ont
pas été consommés, soit quatre fois l'énergie d'une réponse courte.
Précision vérifiée sur une RTX 5060 Laptop, par rapport à la même réponse produite en continu : de -32 à +16 % pour
une réponse isolée de 20 tokens, de -15 à -2 % à partir de 100 tokens.
Limites : seule la carte graphique est mesurée (pas le CPU ni la RAM), et toute
autre activité du GPU pendant la requête est incluse.
"""
import asyncio
import shutil
import subprocess
import time
from bisect import bisect
from functools import lru_cache

import pynvml

from app.config import settings

# La carte renouvelle sa moyenne environ toutes les 0,5 s, à son propre rythme : il faut guetter le changement.
AVERAGE_REFRESH_S = 0.6


def _average_power_w(gpus: list | None = None) -> float | None:
    """Puissance moyenne de la dernière seconde, ou None si une carte ne la donne pas."""
    try:
        values = [pynvml.nvmlDeviceGetFieldValues(gpu, [pynvml.NVML_FI_DEV_POWER_AVERAGE])[0] for gpu in gpus or _gpus()]
    except pynvml.NVMLError:
        return None
    return None if any(value.nvmlReturn for value in values) else sum(value.value.uiVal for value in values) / 1000


@lru_cache
def _gpus() -> list:
    """Cartes NVIDIA de la machine, ou liste vide si l'une d'elles ne donne pas sa puissance moyenne."""
    try:
        pynvml.nvmlInit()
        gpus = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(pynvml.nvmlDeviceGetCount())]
    except pynvml.NVMLError:
        return []
    return gpus if gpus and _average_power_w(gpus) is not None else []


def _instant_power_w() -> float | None:
    try:
        out = subprocess.run([settings.nvidia_smi_path, "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=2)
        values = [float(x) for x in out.stdout.split() if x.replace(".", "", 1).isdigit()]
        return sum(values) if values else None
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def gpu_meter_available() -> bool:
    return settings.measure_gpu_energy and (bool(_gpus()) or shutil.which(settings.nvidia_smi_path) is not None)


class GpuEnergyMeter:
    """Utilisation : async with GpuEnergyMeter() as m: ... ; puis m.result()"""

    def __init__(self):
        self.enabled = gpu_meter_available()
        self.averaged = self.enabled and bool(_gpus())
        self.samples: list[tuple[float, float]] = []   # (instant en s, puissance en W)
        self._finished = False
        self._task = None

    async def _sample(self) -> float | None:
        watts = _average_power_w() if self.averaged else await asyncio.to_thread(_instant_power_w)
        if watts is not None:
            self.samples.append((time.perf_counter(), watts))
        return watts

    async def _watch(self):
        """Relève la puissance avant et pendant la réponse, puis jusqu'à la première moyenne qui en contient la fin."""
        interval = 0.025 if self.averaged else 0.2
        last = await self._sample()
        while not self._finished:
            await asyncio.sleep(interval)
            last = await self._sample()
        deadline = time.perf_counter() + AVERAGE_REFRESH_S
        while self.averaged and time.perf_counter() < deadline and await self._sample() == last:
            await asyncio.sleep(interval)

    async def __aenter__(self):
        if self.enabled:
            self._task = asyncio.create_task(self._watch())
        return self

    async def __aexit__(self, error, *_):
        self._finished = True
        if self._task and error:
            self._task.cancel()
        elif self._task:
            await self._task

    def result(self) -> dict | None:
        if len(self.samples) < 2:
            return None
        times, watts = zip(*self.samples)
        if self.averaged:
            joules, at = 0, times[-1]
            while at > times[0]:
                joules += watts[bisect(times, at + 0.1) - 1]     # moyenne sur la seconde qui finit à cet instant
                at -= 1
            joules = max(0, joules - watts[0] * (times[0] - at))   # la première seconde inclut le repos d'avant
        else:
            joules = sum((t2 - t1) * (w1 + w2) / 2 for (t1, w1), (t2, w2) in zip(self.samples, self.samples[1:]))
        duration = times[-1] - times[0]
        return {
            "energy_wh": joules / 3600,
            "mean_power_w": joules / duration,
            "duration_s": duration,
            "method": "one-second averages (NVML)" if self.averaged else "power samples (nvidia-smi)",
            "scope": "GPU only",
        }
