# Bean Leaf Disease Classifier - End-to-End MLOps Pipeline

## Project Overview
An end-to-end Machine Learning Operations (MLOps) platform that classifies bean leaf images into three categories (`angular_leaf_spot`, `bean_rust`, `healthy`) using Transfer Learning with MobileNetV2. The system provides a FastAPI inference and retraining backend, a Streamlit dashboard, Docker multi-container load balancing, and Locust stress-testing benchmarks.

## Video Demo
* **YouTube Demo Link:** [Insert YouTube Video Link Here]
* **Live UI URL:** [Insert deployed Streamlit URL here]
* **Live API URL:** [Insert deployed FastAPI URL here, e.g. `<url>/docs`]

## Local Setup and Model Training
1. Install dependencies:
   ```bash
   python -m venv venv
   # Windows (Git Bash):
   source venv/Scripts/activate
   # Windows (PowerShell):
   venv\Scripts\Activate.ps1
   # macOS / Linux:
   source venv/bin/activate

   pip install -r requirements.txt
   ```
2. Run the training notebook (`notebook/bean_leaf_mlops.ipynb`) in Jupyter or Colab. It downloads the Makerere beans dataset, trains the MobileNetV2 classifier, and writes `models/_bean_classifier.h5` and `models/metrics.json`.
3. Launch FastAPI and Streamlit locally:
   ```bash
   uvicorn app.api:app --host 0.0.0.0 --port 8000
   streamlit run app/ui.py --server.port 8501
   ```
   (On Windows, set `PYTHONPATH=.` via `$env:PYTHONPATH="."` in PowerShell, or `export PYTHONPATH=.` in Git Bash, before running the above if `src` imports fail.)

## Model Test Metrics
Measured from `models/metrics.json` after the notebook training run, evaluated against `data/test`:

| Metric | Value |
| :--- | :---: |
| Loss | 0.2812 |
| Accuracy | 0.9141 |
| Precision (weighted) | 0.9163 |
| Recall (weighted) | 0.9141 |
| F1-score (weighted) | 0.9139 |

**Retraining smoke test:** not yet run through the API in this pass. A read-only diagnostic evaluation of the existing (unmodified) model against `data/test` was performed to verify the evaluation pipeline only — no training occurred and no weights changed. See `OVERNIGHT_REPORT.md` for that check's numbers.

## Data Fix (2026-11-26)
The local `data/train` folder on disk had been incorrectly replaced with a copy of `data/test` (verified by hash comparison; this was a local filesystem mistake, not a bug in any committed code — no git commit ever touched data files). This did not affect the trained model: `models/_bean_classifier.h5` and `models/metrics.json` are confirmed byte-identical to the single commit that imported them from Colab, and the notebook's own saved training output shows training ran on 1034 images with evaluation on a separate, disjoint 128-image test set. The metrics table above is a genuine test score, not inflated.

The local `data/train` copy has been fixed: re-exported from `AI-Lab-Makerere/beans` (the same source the notebook uses) into a temporary folder, verified to have 1034 images (345/348/341 per class) with zero hash overlap against `data/test`, and confirmed that the re-exported test split is byte-identical to the existing `data/test`. The old duplicate was moved outside the repo, and the verified real split now lives at `data/train`.

## Docker Deployment and Scaling
1. Build and start the multi-container stack:
   ```bash
   docker-compose up --build -d
   ```
2. Scale API instances for load balancing:
   ```bash
   docker-compose up -d --scale api=2
   ```
   Restart the proxy afterward so it picks up the new upstream peers:
   ```bash
   docker-compose restart nginx
   ```

## Locust Load Testing Results
Command: `locust -f locustfile.py --host http://localhost:8000 --headless -u 50 -r 10 -t 1m --csv results/<name> --html results/<name>.html`

| Deployment Topology | Concurrent Users | Duration | Requests/Sec (RPS) | Median Latency (ms) | 95th Percentile Latency (ms) | Failure Rate (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 API Container | 50 | 1m | Not measured | Not measured | Not measured | Not measured |
| 2 API Containers | 50 | 1m | Not measured | Not measured | Not measured | Not measured |

Docker is not installed on the machine this was tested on (no `docker.exe`, no Docker service, confirmed twice), so these load tests could not be run. See `OVERNIGHT_REPORT.md` for details.

## Other Limitations
* Browser/UI-level verification (layout, chart rendering, narrow-width behavior) was done via direct API calls, not an actual browser session, in the most recent automated pass — see `OVERNIGHT_REPORT.md`.
* Feature-chart, loss-curve, and prediction-function cells (notebook Sections 6-8) have been executed against the corrected `data/train` split and their outputs saved in the notebook.
