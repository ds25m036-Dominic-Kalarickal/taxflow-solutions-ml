# Verification log and remaining acceptance checks

## Executed locally during artifact creation
- Training executed from `taxflow/train.py`, with real 3-fold CV and held-out evaluation. All metrics in the manifest originate from that run.
- `python -m pytest -q`: 12 tests passed. API lifespan/model hash, metadata, valid inference, invalid schema/ranges, missing fields, dataset/model checksums, deterministic generator and disjoint split were covered.
- Example inferences through the actual FastAPI TestClient: low example 0.05392333668901583 → `standard_queue`; high example 0.9775818560148666 → `manual_review`.

## Not executed here
Docker executable and Streamlit/MLflow libraries were unavailable; the package installation attempt could not access a usable package index. No Docker build, Streamlit UI execution, or live MLflow publication is claimed. GitHub repository and CI were not executed or created. Synthetic data is a design decision made because no real labeled dataset was supplied.

## Before submission
1. Start Docker Desktop. `docker compose build api frontend tracking` and `docker compose up -d --no-build`.
2. Check `docker compose ps -a`. The API, frontend and tracking should be healthy; `tracking-init` should exit 0. Run `python scripts/smoke_test.py`. Open http://localhost:8501 and manually submit both presets; confirm the UI shows the expected queues and model version. Inspect the MLflow experiment at http://localhost:5000 and verify its 16 completed runs, fold metrics, and selected-model artifacts.
3. Push to GitHub and confirm the CI workflow passes. If any integration check fails, inspect the logs and resolve the failure before submission. Record actual verification results in this file and replace the presentation's pending-test status only after testing.

## Additional executed checks
- Uvicorn was started on local port 18200; a live HTTP `GET /health` returned `ok` and `POST /predict` for the high example returned 0.9775818560148666 with `manual_review`.
- All three Jupyter notebooks were executed with the local Python kernel. Optional Docker and live-server notebook cells were deliberately disabled; the separate Uvicorn check above did run.
- Compose YAML was parsed successfully; this does not replace `docker compose config` or a Docker build.
