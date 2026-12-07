# Vehicle Recommendation System

KNN-based vehicle recommendation system with a FastAPI inference server.

## Project Structure

```
khem_project/
├── data/
│   └── cleaned_data.csv          # Raw dataset
├── models/                        # Saved model & preprocessing artifacts
│   ├── knn_model.joblib
│   ├── scaler.joblib
│   ├── encoder.joblib
│   ├── feature_columns.joblib
│   └── original_data.joblib
├── src/
│   ├── __init__.py
│   ├── config.py                  # Paths, feature lists, hyper-parameters
│   ├── preprocess.py              # Preprocessing pipeline
│   └── train.py                   # Training script
├── api/
│   ├── __init__.py
│   ├── main.py                    # FastAPI application
│   └── schemas.py                 # Pydantic request / response models
├── khem.ipynb                     # Original exploration notebook
├── requirements.txt
└── README.md
```

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the model

```bash
python -m src.train
```

This reads `data/cleaned_data.csv`, fits the scaler + encoder + KNN model,
and saves all artifacts into `models/`.

### 3. Start the API server

```bash
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

### 4. Use the API

- **Swagger docs** — [http://localhost:8000/docs](http://localhost:8000/docs)
- **Health check** — `GET /health`
- **Recommend by index** — `POST /recommend/by-index` (provide `{"index": 100, "top_n": 5}`)
- **Recommend by vehicle** — `POST /recommend/by-vehicle` (provide full vehicle JSON)
- **List vehicles** — `GET /vehicles?skip=0&limit=10`

## API Endpoints

| Method | Path                    | Description                                    |
| ------ | ----------------------- | ---------------------------------------------- |
| GET    | `/health`               | Health check – confirms model is loaded        |
| POST   | `/recommend/by-index`   | Get recommendations for a dataset row by index |
| POST   | `/recommend/by-vehicle` | Get recommendations for a custom vehicle       |
| GET    | `/vehicles`             | Paginated list of vehicles in the dataset      |
