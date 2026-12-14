# Mettre le modèle de résiliation en service

TP2 MLOps, Ahmed Amine Sekkat, EIL Côte d’Opale.

Le registre MLflow fournit la version 1 de `churn-predictor` via l’alias `production`. Cette version est la régression logistique retenue au TP1 sur les données `data-v2` (F1 de 0,7443). Le registre a été reconstitué à partir des scripts d’origine. Le nouveau run de production est `6f0825f212c84d9096b1fb7e8f3fde43`.

## Reproduire les vérifications

Depuis la racine du dépôt sous PowerShell, avec Python 3.12 en local.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe -m uvicorn src.app:app --port 8000
```

Le modèle exporté est déjà dans `models/production_model/`. Pour le régénérer depuis le registre du TP1, lancer `python src/export_model.py` dans le même environnement que `src/train.py`. Si le TP1 a utilisé un `MLFLOW_TRACKING_URI` personnalisé, reprendre cette valeur. Le script résout l’alias puis conserve la signature du modèle exporté.

Dans [Swagger](http://127.0.0.1:8000/docs), ouvrir `POST /predict`, cliquer sur **Try it out**, puis exécuter ce corps JSON. Refaire la requête avec une facture de `-10`. Le serveur renvoie respectivement HTTP 200 et HTTP 422.

```json
{"anciennete_mois": 2, "facture_mensuelle": 95.5, "appels_sav": 4, "type_contrat": "Mensuel"}
```

Avec Docker Desktop démarré, utiliser un second terminal. La dernière commande nettoie le conteneur après la vérification.

```powershell
docker build -t churn-api:v1 .
docker run -d --name churn-service -p 8080:8000 churn-api:v1
curl.exe -fsS http://localhost:8080/health
$client = '{"anciennete_mois":48,"facture_mensuelle":45.0,"appels_sav":0,"type_contrat":"Deux_ans"}'
Set-Content -LiteralPath client-docker.json -Value $client -Encoding ascii
curl.exe -fsS -H 'Content-Type: application/json' --data-binary '@client-docker.json' http://localhost:8080/predict
Remove-Item -LiteralPath client-docker.json
docker stop churn-service
docker rm churn-service
```

Pour l’audit de dérive, le CSV de référence vient du stockage DVC du TP1. Sur une copie fraîche du dépôt, disposer du dossier `stockage-dvc` et configurer son chemin local. L’empreinte MD5 attendue de `data/raw/churn.csv` est `0474836411f3ba8a13d36e12a5b58048`.

```powershell
.\.venv\Scripts\python.exe -m dvc remote modify --local local_remote url C:\chemin\vers\stockage-dvc
.\.venv\Scripts\python.exe -m dvc pull
.\.venv\Scripts\python.exe src/generate_data.py drifted
.\.venv\Scripts\python.exe src/monitor.py
start drift_report.html
```

## Questions de synthèse

### 1. Valider les requêtes et isoler le modèle

Pydantic vérifie les quatre champs avant la conversion en DataFrame et l’appel à `model.predict()`. Les deux variables entières sont bornées, la facture doit être strictement positive et inférieure ou égale à 500 euros, et le contrat doit appartenir aux trois valeurs prévues. Une requête invalide reçoit un HTTP 422. Une requête valide reçoit un HTTP 503 si le chargement du modèle a échoué.

Le stockage `mlruns/` en mode fichier contient des chemins d’artefacts propres au poste. FastAPI consomme un export MLflow autonome, placé dans l’image et chargé au démarrage. La variable `MODEL_URI` permet de choisir un autre artefact. `GET /health` expose séparément l’état de chargement via `model_loaded`.

### 2. Interpréter la dérive

Le rapport compare les quatre variables d’entrée des 1 500 clients de référence aux 600 clients simulés. Le générateur augmente les factures de 35 % avant plafonnement et favorise les contrats mensuels. Evidently 0.4.39 choisit ses tests selon le type de variable et la taille de la référence. Au-delà de 1 000 observations de référence, il applique ici la distance de Wasserstein normalisée aux variables numériques et celle de Jensen–Shannon au contrat. Le sujet cite aussi Kolmogorov–Smirnov et le khi-deux, employés selon le type de variable sur des références plus petites.

| Variable | Test | Score | Seuil | Dérive |
|---|---|---:|---:|---|
| `anciennete_mois` | Wasserstein normalisée | 0,031447 | 0,1 | Non |
| `appels_sav` | Wasserstein normalisée | 0,034331 | 0,1 | Non |
| `facture_mensuelle` | Wasserstein normalisée | 1,091157 | 0,1 | Oui |
| `type_contrat` | Jensen–Shannon | 0,217340 | 0,1 | Oui |

Deux colonnes sur quatre franchissent leur seuil. La part de 0,5 atteint le seuil de dérive globale, donc `dataset_drift` vaut `True`. Cette sortie décrit la distribution des entrées. L’évolution de la qualité prédictive se mesurerait sur des observations dont l’issue est connue.

### 3. Relier la dérive à un entraînement

Un workflow planifié lirait la sortie booléenne de `monitor.py`. Une dérive déclencherait `train.py` quand des données étiquetées et contrôlées seraient disponibles. Le modèle candidat et le modèle en service seraient évalués sur le même jeu de validation figé, avec le F1 comme critère de comparaison et une règle de promotion définie avant l’évaluation. Si le candidat satisfait cette règle, son pipeline serait enregistré dans MLflow puis exporté pour la suite de tests et le build Docker. La promotion de l’alias interviendrait après validation de ces contrôles. Cette boucle est proposée pour le TP3.

### 4. Contrôles et preuves

| Contrôle | Résultat observé | Preuve |
|---|---|---|
| Swagger, cas valide | HTTP 200, prédiction `1`, risque `Eleve` | [Réponse Swagger](docs/captures/swagger-200.png) |
| Swagger, facture négative | HTTP 422 sur `facture_mensuelle` | [Erreur de validation](docs/captures/swagger-422.png) |
| API dans Docker | `/health` indique `model_loaded: true`, prédiction `0`, risque `Faible` | Requêtes de validation sur le port 8080 |
| Dérive globale | `True`, 2 variables sur 4 | [Résumé Evidently](docs/captures/derive-resume.png) |
| Dérive par variable | Facture et contrat au-dessus du seuil | [Tableau Evidently](docs/captures/derive-variables.png) |
| Pytest sur Windows | `3 passed` | `python -m pytest -v` |
| GitHub Actions | Installation, tests et build réussis | [Exécution du workflow](https://github.com/aminesekkat77/mlops-churn-project/actions/runs/49250644305) · [Détail du job](https://github.com/aminesekkat77/mlops-churn-project/actions/runs/49250644305/job/151519541262) · [Extrait du journal du premier lancement](docs/validation-ci.txt) |

Le workflow effectue l’installation, les tests et le build sur Ubuntu 24.04 avec Python 3.9. Docker Desktop affichait `1.58GB` pour `churn-api:v1` via `docker image ls`. Le rapport de dérive porte sur des données de production simulées. Le périmètre du TP2 s’arrête à la validation de la construction de l’image.

![Les deux premiers lancements de GitHub Actions ont réussi sur main.](docs/captures/actions-vert.jpg)

![Détail du job test-and-build avec l’installation, les tests et la construction de l’image réussis.](docs/captures/actions-job.jpg)
