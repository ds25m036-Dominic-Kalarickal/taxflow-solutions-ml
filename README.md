# TaxFlow Solutions — Payment Review Triage

**Solution Deployment & Communication · FH Technikum Wien · Group A**

> Educational prototype using **synthetic data only**. This application does not calculate withholding tax, determine legal compliance, interpret tax treaties, approve payments, or provide tax advice.

## 1. Problem and scope

TaxFlow Solutions proposes automation of cross-border withholding-tax compliance, contract checking, data quality and certificate management. This course project implements one limited module: a supervised binary classifier that estimates whether a fictional payment should be prioritized for human review. The underlying TaxFlow business concept is broader than this implementation. A deterministic rules engine and qualified human review would still be required for real tax decisions.

## 2. Quick start (Docker Desktop or Docker Engine + Compose v2)

Install Docker, unzip this repository, and open a terminal in the folder containing `compose.yaml`. On Windows, start Docker Desktop and use Linux containers. Internet access is required for the initial image build.

```bash
docker compose build api frontend tracking
docker compose up -d --no-build
docker compose ps -a
docker compose logs tracking-init
```

Open:

| Service | Address | Purpose |
|---|---|---|
| Streamlit | http://localhost:8501 | Submit a fictional payment and inspect results |
| FastAPI Swagger | http://localhost:8000/docs | REST interface and OpenAPI schema |
| MLflow | http://localhost:5000 | Experiment metrics, parameters and artifacts |

`tracking-init` is a one-shot service; exit code **0** is expected. It publishes the actual recorded offline experiments to MLflow, not new training runs. Wait for it to finish before looking for the runs. In MLflow select **TaxFlow synthetic payment review**. Expect 13 tuning runs, 2 baselines and 1 selected-model run for the bundled model. Run an end-to-end smoke test from the host (Python 3 required):

```bash
python scripts/smoke_test.py
```

For troubleshooting: `docker compose logs api frontend tracking tracking-init`. If a port is already in use, stop the conflicting service or change the host port and update links/tests accordingly. Stop the stack with `docker compose down`. `docker compose down -v` also removes the experiment database and artifacts stored in the Docker volume (not the committed artifacts); use only if you intend to reset them.

## 3. Architecture

```mermaid
flowchart LR
  U[User] --> F[Streamlit frontend :8501]
  F -->|POST /predict JSON| A[FastAPI :8000]
  A --> M[Versioned sklearn pipeline]
  A -->|Probability + queue| F
  D[Synthetic dataset] --> T[Offline training and CV]
  T --> M
  T --> R[Metrics and manifest]
  R --> P[Tracking-init publisher]
  P --> L[MLflow :5000]
  L --> V[(Persistent tracking volume)]
```

The API loads the model once at startup and checks its SHA-256 against the manifest. Streamlit communicates with the API over the Compose network (`http://api:8000`); it never loads the model itself. The API and frontend have separate images. MLflow and the one-shot publisher share an image. Published host ports are loopback-only; this is a local demo, not an authenticated public service.

## 4. REST API

- `GET /health`: service status and model version.
- `GET /model-info`: model metadata, split sizes, selected parameters and evaluation metrics.
- `POST /predict`: validates a payment and returns the estimated probability of review, threshold, queue recommendation, model version, observed flags and disclaimer. Invalid inputs return HTTP 422.

Use the interactive Swagger UI or the example request in `docs/example_high.json`. In a Bash terminal:

```bash
curl -X POST http://localhost:8000/predict -H 'Content-Type: application/json' --data @docs/example_high.json
```

In PowerShell: `Invoke-RestMethod -Uri http://localhost:8000/predict -Method Post -ContentType 'application/json' -InFile docs/example_high.json`. The bundled model gives approximately 0.978 for the high example and 0.054 for the low example. A standard-queue recommendation is **not** an approval. Flags describe inputs, not causal model explanations.

## 5. ML workflow and results

- 6,000 fictional payments, 9 pre-decision features, binary target `needs_review` (26.8% positive).
- Data generated with seed 42. A noisy stochastic label generator encodes assumed signals, not tax legislation or expert labels.
- Stratified 60/20/20 train/validation/test split (3,600/1,200/1,200). Preprocessing is inside each CV pipeline. No test tuning.
- Three families: logistic regression, random forest, histogram gradient boosting. 13 parameter combinations evaluated using three-fold stratified training CV; selection by mean average precision (AP).
- Validation F2 selects the threshold (0.14), prioritizing recall over precision. Test set held out until evaluation.

| Test metric | Prior baseline | Fixed heuristic | Selected logistic regression |
|---|---:|---:|---:|
| Average precision | 0.268 | 0.399 | 0.646 |
| ROC-AUC | 0.500 | 0.705 | 0.800 |
| Precision | 0.000 | 0.437 | 0.350 |
| Recall | 0.000 | 0.773 | 0.907 |
| F2 | 0.000 | 0.670 | 0.688 |
| Review rate | 0.000 | 0.473 | 0.693 |

The prior baseline predicts a constant probability and uses a fixed 0.5 threshold. The heuristic flags a cross-border payment with missing/expired residence certificate, or incomplete contract/vendor data. These are comparison policies, not legal rules. The classifier catches 291 of 321 positive test records but also flags 540 of 879 negative records. Its higher recall costs substantially more review work: 69.3% of all payments are flagged, versus 47.3% for the heuristic. This may be unacceptable in a real operation; tune against real costs and workload, not synthetic F2 alone. AP compares score ranking and is not the same as thresholded precision.

## 6. Tracking, tuning and reproducibility

**Why MLflow rather than W&B:** MLflow is self-hosted and can run locally without a hosted account, API key or external data transfer; experiment comparisons and artifact storage fit the deployment focus. The offline training script records each real CV run, fold scores, parameters, threshold sweep, held-out predictions and charts as JSON/CSV/PNG. The publisher imports these records into MLflow (runs explicitly tagged `imported_offline_training`), including both baselines and the selected-model evaluation. Run creation time is publication time, not the original training time. The selected run contains the exact joblib model, dataset, splits, generator/training source and manifest. Dataset, split, source and model SHA-256 hashes plus seed/package versions enable traceability. The publisher verifies checksums and skips already-finished model/run keys. MLflow is used for tracking and artifact versioning, not a production model registry.

Training is intentionally offline; no training takes place on inference requests. Run locally with Python 3.13 (from repo root):

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements-train.txt
python -m taxflow.train
```

Rebuilding regenerates the data and artifacts and may change byte hashes across environments. Review `artifacts/manifest.json` and compare metrics before promoting a new model. Rebuild all images after training to keep model and dashboard versions aligned. This workflow pins direct dependencies; the manifest records actual training versions. Full transitive lockfiles and image digest pinning are future hardening tasks.

## 7. Local development and tests (without Docker)

```bash
python -m pip install -r requirements-api.txt -r requirements-train.txt -r requirements-frontend.txt pytest==9.0.2 httpx==0.28.1
python -m pytest -q
python -m uvicorn taxflow.api:app --port 8000
```

In a second terminal with the same environment: `python -m streamlit run frontend/app.py`. For MLflow use Docker or a separate Python 3.12 environment with `requirements-tracking.txt`; start `mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlflow.db`, then run `python tracking/publish.py` from that environment. See the HOW-TO notebooks for step-by-step details.

## 8. Course deliverables and learning

| Criterion (5 points each) | Evidence |
|---|---|
| Basics | Working trained model and API; Streamlit inference UI source |
| REST + frontend | `taxflow/api.py`, `frontend/app.py`, API tests, Swagger |
| ML model | `artifacts/model.joblib`, `taxflow/train.py`, model manifest |
| Tracking | `tracking/publish.py`, MLflow service, 13 tuning trials and versioned artifacts |
| Documentation | README, 3 HOW-TO notebooks, presentation, model card |
| Docker Compose | `compose.yaml`, 3 Dockerfiles, health checks, smoke test and GitHub Actions |

**Important learnings:** separate training from inference; persist preprocessing with the classifier; choose metrics before viewing test results; review recall/workload trade-offs; validate schemas at service boundaries; version datasets and models; make deployment repeatable rather than depending on notebook state. Key limitations are synthetic labels, unknown real-world performance, no legal validation, no security/authentication for production, and no deployment to a cloud environment.

**Verification status:** the supplied model was trained and the 12 local API/data tests passed. Docker, Streamlit and MLflow were not available in the creation environment; the Compose integration and dashboard publication require verification on a machine with Docker and network access. The CI workflow is included but has not run on GitHub yet. See `docs/verification.md` for precise evidence and acceptance steps. Do not claim those integration checks passed until they actually do.

## 9. GitHub submission

Create a repository in GitHub (private if required by the course), then from the unzipped root:

```bash
git init
git add .
git commit -m "TaxFlow ML deployment project"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
git push -u origin main
```

Replace the placeholder URL. Confirm Actions passes and submit the repository URL on Moodle as instructed. No repository has been created or pushed by this package. Add real group member names and confirm the project scope and documentation with the team before submission. For the live demo, use the low and high presets, open Swagger, then show MLflow and the Docker services. Use `docs/TaxFlow_Final_Presentation.pptx` as the English technical presentation.
