Lien de drive :https://drive.google.com/drive/folders/1ap3xPZZWL9PEyFQ-FgSwm-_CSsJIVVz2?hl=fr&fbclid=c

# LABIB · MindShift 3.0

LABIB choisit un modèle de langage local ou hébergé selon la difficulté de la requête. Après l’envoi, il affiche une estimation de l’énergie et de l’eau, la famille du modèle et une piste pour réduire la consommation.

## Démarrer

Il faut Python 3.14. Chaque terminal s’ouvre à la racine du dépôt.

### Windows (PowerShell)

Une seule fois :

```powershell
py -3.14 -m venv .venv
.venv\Scripts\python.exe -m pip install -r labib_backend\requirements.txt
if (-not (Test-Path labib_backend\.env)) { Copy-Item labib_backend\.env.example labib_backend\.env }
```

Ensuite, à chaque utilisation :

```powershell
.venv\Scripts\python.exe run.py
```

Cette commande démarre l’API et l’interface dans le même terminal. Ouvrez <http://127.0.0.1:5500/app.html#router>, sélectionnez **Live backend**, puis envoyez un prompt. `Ctrl+C` arrête tout. Pour obtenir une réponse, configurez Ollama, FreeToken ou un fournisseur cloud dans `labib_backend/.env`. Sans moteur, LABIB affiche seulement sa décision.

Pour essayer sans aucun modèle, ajoutez `--demo` : LABIB utilise alors des fournisseurs de test et une base séparée. Si le port 5500 est déjà pris, ajoutez `--frontend-port 3000`.

Pour lancer les tests :

```powershell
.venv\Scripts\python.exe -m pytest -q labib_backend\tests
```

Refaire le clustering et réentraîner le modèle d’énergie est facultatif. La première commande recalcule les familles en une à trois minutes et met à jour ensemble les fichiers de l’API, les figures et la simulation. La seconde remplace les fichiers de `labib_backend/models/`. Relancez ensuite l’API.

```powershell
.venv\Scripts\python.exe -m src.clustering
.venv\Scripts\python.exe labib_backend\train.py
```

### macOS et Linux (Make)

```bash
python3.14 -m venv .venv
.venv/bin/python -m pip install -r labib_backend/requirements.txt
test -f labib_backend/.env || cp labib_backend/.env.example labib_backend/.env
make run DEMO=1
```

`make run DEMO=1` démarre l’API, l’interface et les fournisseurs de test avec une base séparée. `make run` utilise vos réglages de `labib_backend/.env`. `make clustering` refait les familles, `make train` relance l’entraînement et `make test` les tests. Ces commandes fonctionnent aussi sous Windows si Make est installé (`winget install ezwinports.make`).

### Navigateur des tests

Les tests de l’interface utilisent Chromium. S’il manque, installez-le avec `python -m playwright install chromium`, en utilisant le Python de `.venv`. Les métriques prêtes à présenter et l’importance des variables se trouvent dans [metrics.json](labib_backend/models/metrics.json) et [feature_importance.png](labib_backend/models/feature_importance.png). Les hypothèses, les limites et la configuration sont décrites dans le [README du backend](labib_backend/README.md).
# LABIB — Backend (FastAPI)

Routeur de LLM **local / datacenter** piloté par le **catalogue du clustering** (`labib_backend/data/model_profiles.csv`).
Pour chaque requête : analyse → choix du lieu d'exécution et du modèle adéquat → exécution réelle
(Ollama, FreeToken ou API cloud) → Quality Guardian (escalade si besoin) → impact environnemental avec sa source.

## 1. Installation
Voir « Démarrer » ci-dessus.

## 2. Moteur local (au choix)
**Ollama** (Windows, Mac, Linux ; carte graphique non obligatoire)
```bash
ollama pull llama3.1:8b      # modèle présent dans le dataset → comparaison « même modèle »
ollama serve
```
**FreeToken** (carte NVIDIA RTX 30/40/50) : lancez FreeToken, puis dans `.env` :
```
LOCAL_ENGINE=freetoken
FREETOKEN_BASE_URL=http://127.0.0.1:<port>/v1   # le port affiché par FreeToken
FREETOKEN_MODEL=<nom du modèle chargé>
```
FreeToken expose une API compatible OpenAI : LABIB l'appelle comme n'importe quel fournisseur.

## 3. Cloud (facultatif)
Renseignez `CLOUD_API_KEY` (et `CLOUD_BASE_URL` pour un autre fournisseur compatible OpenAI).
`CLOUD_MODEL_MAP` relie les variantes du dataset aux modèles du fournisseur, avec le niveau de raisonnement quand il existe.

OpenAI retire ses anciens modèles ([calendrier](https://developers.openai.com/api/docs/deprecations)). Fin décembre 2026,
la table par défaut ne contient donc que des modèles du dataset encore en service : GPT-4.1, GPT-4.1 mini et GPT-4o mini
jusqu'au 14 janvier 2027, GPT-5.1 jusqu'au 1er avril 2027. LABIB cesse de les proposer à ces dates. Il faudra alors
remplir `CLOUD_MODEL_MAP` avec des modèles du dataset que votre fournisseur propose encore.

## 4. Lancer
Voir « Démarrer » ci-dessus.
- Documentation interactive : http://127.0.0.1:8000/docs
- Dans le frontend : Smart Router → bouton **Live backend**.

## 5. Comment LABIB décide
1. **Analyse** (`services/analysis.py`) : type de tâche, complexité 0-100 avec ses signaux,
   longueur de réponse attendue (300 / 1000 / 1500 / 2000 tokens), barre de qualité
   = % du meilleur score disponible sur le benchmark de la tâche (code → LiveCodeBench,
   raisonnement → GPQA, autres → IFBench).
2. **Décision** (`services/decision.py`) sur le catalogue du clustering :
   - modèles éligibles : rapides sans réflexion pour une tâche simple, sinon score ≥ barre ;
   - **local** si la tâche est simple ou si le modèle local passe la barre ;
   - sinon **datacenter** : modèle exécutable le plus sobre qui passe la barre ;
   - le « modèle idéal » de tout le catalogue est aussi renvoyé, pour la transparence.
3. **Exécution** (`services/providers.py`) avec **mesure réelle de l'énergie GPU** en local
   (`services/measure.py`, puissance donnée par la carte NVIDIA, GPU seul).
4. **Quality Guardian** (`services/quality.py`) : contrôles adaptés à la tâche ; une escalade
   vers un modèle cloud plus fort si la réponse échoue, sauf si l'exécution locale est imposée.
5. **Impact** (`services/impact.py`), toujours avec sa source :
   `measured_gpu` · `dataset_profile` · `dataset_proxy` · `cluster_proxy`,
   et comparaison avec la référence `BASELINE_MODEL` (GPT-5 high par défaut).

`dry_run: true` dans `/route` renvoie la décision et l'impact estimé sans appeler de LLM :
utile pour une démo sans moteur.

## 6. Endpoints
| Méthode | Chemin | Rôle |
|---|---|---|
| GET | `/api/v1/health` | État : moteur local, cloud, mesure GPU, taille du catalogue |
| GET | `/api/v1/models` | Modèles locaux installés, correspondances dataset, modèles cloud exécutables |
| GET | `/api/v1/catalog?length=1000` | Profils du clustering (énergie, carbone, eau, scores, cluster) |
| GET | `/api/v1/clusters` | Profils médians des clusters |
| POST | `/api/v1/route` | Analyse + routage + exécution + contrôle + impact |
| GET | `/api/v1/analytics/summary` · `/history` | Totaux, part locale, carbone évité, historique |
| GET / PUT | `/api/v1/budget` | Éco-budget avec alertes à 80 % |
| POST | `/api/v1/simulator` | Simulation de répartition, coefficients = médianes des clusters |

## 7. Familles de modèles
Le clustering regroupe les modèles selon quatre mesures à 1 000 tokens : énergie, Intelligence Index, délai avant
le premier mot et débit. Chaque déploiement (un modèle chez un hébergeur) compte une fois. Valeurs médianes :

| Famille | Déploiements | Énergie | Intelligence Index | Premier mot | Débit |
|---|---:|---:|---:|---:|---:|
| C1 · Sobre et rapide | 14 | 0,5 Wh | 12,5 | 0,4 s | 142 tokens/s |
| C2 · Équilibré | 27 | 2,9 Wh | 19 | 0,6 s | 54 tokens/s |
| C3 · Raisonnement rapide | 24 | 3,9 Wh | 34 | 18,6 s | 131 tokens/s |
| C4 · Puissant mais gourmand | 13 | 21,4 Wh | 36 | 66,7 s | 40 tokens/s |

- **Refaire le clustering** : `python -m src.clustering`, ou le [notebook](notebooks/02_clustering_and_analysis.ipynb),
  qui explique chaque étape et demande en plus `requirements-clustering.txt`. Les deux partent de
  `outputs/environmental_dataset_clean.csv`. Le fichier brut `Data/master_environmental_dataset.csv` n'est pas distribué
  avec le projet et n'est pas nécessaire ici. Seul le notebook d'exploration `analyse_environnementale_llm.ipynb` en a besoin.
- **Une seule échelle pour l'indice** : la version 4.0 de l'Intelligence Index a abaissé tous les scores en janvier 2026.
  Les scores des modèles retirés avant cette date sont convertis (erreur moyenne : 1,7 point).
- **Modèles sans indice** : 17 modèles sur 20 sont placés d'après l'énergie, le délai et le débit. Claude 3 Opus, Grok 3 et
  Mistral Small (Feb) restent « Non classé », car ils sont à mi-chemin entre deux familles.
- **À savoir** : les modèles forment un continuum. Un découpage en six familles obtient presque le même score que quatre.
  De C3 à C4, l'indice médian gagne 2 points et l'énergie est multipliée par 5,5.

## 8. Tests sans LLM
`labib_backend/tests/fake_engines.py` imite Ollama et une API compatible OpenAI. Les commandes sont dans « Démarrer ».

## 9. Limites
- L'analyse de complexité est une heuristique explicable, pas un classifieur entraîné.
- Le Quality Guardian détecte les réponses manifestement insuffisantes ; il ne vérifie pas la vérité.
- Les valeurs du dataset sont des estimations médianes, pas des mesures de chaque requête.
- La mesure GPU ne couvre pas le CPU ni la RAM ; le carbone local utilise un facteur de conversion.

