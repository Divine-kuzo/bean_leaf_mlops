# Bean Leaf Disease Classifier - End-to-End MLOps Pipeline

## Project Overview
An end-to-end Machine Learning Operations (MLOps) platform that classifies bean leaf images into three categories (`angular_leaf_spot`, `bean_rust`, `healthy`) using Transfer Learning with MobileNetV2. The system provides a FastAPI inference and retraining backend, a Streamlit dashboard, Docker multi-container load balancing, and Locust stress-testing benchmarks.

## Video Demo
* **YouTube Demo Link:** [Insert YouTube Video Link Here](https://youtube.com)

## Local Setup and Model Training
1. Install dependencies:
   ```bash
   python -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```
2. Run the training notebook:
   ```bash
   jupyter nbconvert --to notebook --execute --inplace notebook/bean_leaf_mlops.ipynb
   ```
3. Launch FastAPI and Streamlit locally:
   ```bash
   PYTHONPATH=. uvicorn app.api:app --host 0.0.0.0 --port 8000
   PYTHONPATH=. streamlit run app/ui.py --server.port 8501
   ```

## Docker Deployment and Scaling
1. Build and start the multi-container stack:
   ```bash
   docker-compose up --build -d
   ```
2. Scale API instances for load balancing:
   ```bash
   docker-compose up -d --scale api=2
   ```

## Locust Load Testing Results
Command: `locust -f locustfile.py --host http://localhost:8000` (50 concurrent users, spawn rate 10/s)

| Deployment Topology | Concurrent Users | Requests/Sec (RPS) | Median Latency (ms) | 95th Percentile Latency (ms) | Failure Rate (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 1 API Container (`--scale api=1`) | 50 | Pending | Pending | Pending | Pending |
| 2 API Containers (`--scale api=2`) | 50 | Pending | Pending | Pending | Pending |
