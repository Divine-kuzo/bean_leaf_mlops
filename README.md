# Bean Leaf Disease Classifier

This project looks at a photo of a bean leaf and says if the leaf is sick or healthy.

It knows three labels:

| Label               | Meaning                                |
| :------------------ | :------------------------------------- |
| `angular_leaf_spot` | The leaf has angular leaf spot disease |
| `bean_rust`         | The leaf has bean rust disease         |
| `healthy`           | The leaf is healthy                    |

The model is MobileNetV2. We started from a model that was already trained on many images, then trained it more on bean leaves (this is called transfer learning).

## Links

- **Video demo:** https://drive.google.com/drive/folders/1aWGgj6UO6i1CMAt0H8KrtQ7f94qrE8zo?usp=sharing
-  or ON ** YOUTUBE**:  https://youtu.be/OXc_tr80BK0
- **Web app (UI):** http://68.183.170.97/
- **API docs:** http://68.183.170.97/api/docs

## What is inside

| Part                             | What it does                                                              |
| :------------------------------- | :------------------------------------------------------------------------ |
| `notebook/bean_leaf_mlops.ipynb` | Trains the model and shows charts about the data                          |
| `src/`                           | Code to prepare images, train, and predict                                |
| `app/api.py`                     | The API (FastAPI). It makes predictions and retrains the model            |
| `app/ui.py`                      | The web app (Streamlit). People use this to upload photos                 |
| `models/`                        | The trained model (`_bean_classifier.h5`) and its scores (`metrics.json`) |
| `data/train`, `data/test`        | Training images and test images                                           |
| `locustfile.py`                  | A load test that sends many requests to the API                           |

## How well the model works

These scores come from the test images in `data/test`. The model never saw these images during training.

| Score     | Value  |
| :-------- | :----: |
| Accuracy  | 91.4%  |
| Precision | 91.6%  |
| Recall    | 91.4%  |
| F1 score  | 91.4%  |
| Loss      | 0.2812 |

## The API

| Address                | What it does                                                         |
| :--------------------- | :------------------------------------------------------------------- |
| `GET /health`          | Says if the API is running and the model is loaded                   |
| `POST /predict`        | Send one leaf photo. Get back the label and how sure the model is    |
| `POST /upload-retrain` | Send a `.zip` of new photos. The model trains on them and gets saved |

When the app runs in Docker, these addresses start with `/api` (for example `/api/health`).

### Zip file for retraining

Put the photos in one folder per label, like this:

```
my_photos.zip
├── angular_leaf_spot/
├── bean_rust/
└── healthy/
```

After retraining, the new model is tested on `data/test`, and the new scores are saved.

## Run it on your computer

You need **Python 3.12**. The model was saved with Keras 3.13, and Keras 3.13 does not work on older Python.

1. Install the packages:
   ```bash
   python -m venv venv
   source venv/Scripts/activate      # Windows (Git Bash)
   # venv\Scripts\Activate.ps1       # Windows (PowerShell)
   # source venv/bin/activate        # macOS / Linux
   pip install -r requirements.txt
   ```
2. Start the API in one terminal:
   ```bash
   uvicorn app.api:app --port 8000
   ```
3. Start the web app in a second terminal:
   ```bash
   streamlit run app/ui.py --server.port 8501
   ```
4. Open http://localhost:8501 in your browser.

If you get an error like `No module named src`, run `export PYTHONPATH=.` (Git Bash) or `$env:PYTHONPATH="."` (PowerShell) first.

To train the model again from the start, run the notebook in Jupyter or Google Colab.

## Run it with Docker

### One container (used for the server and for Render)

One container runs the API, the web app, and nginx. nginx sends `/` to the web app and `/api/` to the API.

```bash
docker build -t bean-leaf .
docker run -d -p 80:80 -e PORT=80 bean-leaf
```

Then open http://localhost/ for the web app and http://localhost/api/docs for the API.

To deploy on Render, connect this repo. Render reads `render.yaml` and builds the `Dockerfile`.

### Many containers (to test load balancing)

```bash
docker compose up --build -d            # start everything
docker compose up -d --scale api=2      # run 2 copies of the API
docker compose restart nginx            # let nginx find the new copy
```

The API is at http://localhost:8000 and the web app is at http://localhost:8501.

## Load test

This sends 50 fake users to the API for 1 minute:

```bash
locust -f locustfile.py --host http://localhost:8000 --headless -u 50 -r 10 -t 1m --csv results/test --html results/test.html
```

For the live server, use `--host http://68.183.170.97/api`.

| Setup            | Users | Time  | Requests per second | Median time (ms) | 95% time (ms) | Failed (%)  |
| :--------------- | :---: | :---: | :-----------------: | :--------------: | :-----------: | :---------: |
| 1 API container  |  50   | 1 min |     Not run yet     |   Not run yet    |  Not run yet  | Not run yet |
| 2 API containers |  50   | 1 min |     Not run yet     |   Not run yet    |  Not run yet  | Not run yet |

## Things to know

- The live server is small (1 CPU, 1 GB memory). Retraining on it is slow.
- On Render, files are deleted when the app restarts. A model you retrain there goes back to the original model after a restart.
