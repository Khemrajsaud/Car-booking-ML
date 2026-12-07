# Car Booking ML — Vehicle Recommendation System

KNN-based vehicle recommendation system with a FastAPI inference server for Kathmandu Valley car rentals.

## Project Overview

This project recommends similar vehicles based on attributes (brand, model, type, year, price, fuel type, seating capacity, location) using a K-Nearest Neighbors (KNN) model. It includes:

- A preprocessing + training pipeline (`src/`)
- A saved KNN model bundle (`models/`)
- A FastAPI inference API (`api/`)
- An exploration notebook (`khem.ipynb`)

## Project Structure

```
car-booking-ML/
├── data/
│   └── nepali_cars_knn_kathmandu_valley_1200.csv   # Raw dataset (1200 vehicles)
├── models/
│   └── knn_model.joblib                             # Saved KNN model bundle
├── src/
│   ├── __init__.py                                  # Package marker
│   ├── config.py                                    # Paths, feature lists, hyper-parameters
│   ├── preprocess.py                                # Preprocessing pipeline (scale/encode)
│   └── train.py                                     # KNN training script
├── api/
│   ├── __init__.py                                  # Package marker
│   ├── main.py                                      # FastAPI application + endpoints
│   └── schemas.py                                   # Pydantic request/response models
├── khem.ipynb                                       # Original exploration notebook
├── requirements.txt                                 # Python dependencies
├── README.md                                        # Project README
└── DOCUMENTATION.md                                 # This file
```

## Directory Details

### `data/`

Contains the raw training dataset:

| File | Description |
|------|-------------|
| `nepali_cars_knn_kathmandu_valley_1200.csv` | 1200 vehicle records with attributes used for recommendations |

### `models/`

Contains the persisted model artifact:

| File | Description |
|------|-------------|
| `knn_model.joblib` | Joblib bundle with `knn_model`, `scaler`, `encoder`, `feature_columns`, `original_data` |

### `src/`

Training and preprocessing package.

**`src/config.py`** — Configuration constants:
- `BASE_DIR`, `DATA_DIR`, `MODEL_DIR` — path resolution
- `RAW_DATA_PATH` — path to the CSV dataset
- `KNN_MODEL_FILE`, `SCALER_FILE`, `ENCODER_FILE`, `FEATURE_COLUMNS_FILE`, `ORIGINAL_DATA_FILE` — artifact paths
- `NUMERICAL_FEATURES` — `["year", "price_per_day", "seating_capacity"]`
- `CATEGORICAL_FEATURES` — `["brand", "model", "type", "fuel_type", "location"]`
- `N_NEIGHBORS = 6` — 5 recommendations + query itself
- `KNN_ALGORITHM = "brute"`, `KNN_METRIC = "euclidean"`

**`src/preprocess.py`** — Preprocessing pipeline:
- `load_data(path)` — load CSV into DataFrame
- `fit_scaler(df)` — fit `StandardScaler` on numerical features
- `fit_encoder(df)` — fit `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` on categorical features
- `transform_scaler(scaler, df)` / `transform_encoder(encoder, df)` — transform using fitted artifacts
- `build_processed_df(scaled_df, encoded_df)` — concatenate numerical + categorical frames
- `preprocess_single_record(record, scaler, encoder, feature_columns)` — preprocess one vehicle dict into training feature space, aligning columns with `fill_value=0`
- `save_artifacts(...)` / `load_artifacts()` — persist/load scaler, encoder, feature columns, original data

**`src/train.py`** — Training script (`python -m src.train`):
1. Loads raw data from `data/nepali_cars_knn_kathmandu_valley_1200.csv`
2. Fits scaler + encoder, builds processed feature matrix
3. Trains `NearestNeighbors(n_neighbors=6, algorithm="brute", metric="euclidean")`
4. Saves model bundle to `models/knn_model.joblib`

### `api/`

FastAPI inference server.

**`api/schemas.py`** — Pydantic models:

| Class | Fields |
|-------|--------|
| `VehicleInput` | `brand`, `model`, `type`, `year`, `price_per_day`, `fuel_type`, `seating_capacity`, `location` |
| `VehicleRecommendation` | `index`, `distance`, `car_id`, `brand`, `model`, `type`, `year`, `price_per_day`, `fuel_type`, `seating_capacity`, `location`, `image` |
| `RecommendationResponse` | `query` (dict), `recommendations` (list) |
| `RecommendByIndexRequest` | `index` (ge=0), `top_n` (1–20, default 5) |
| `HealthResponse` | `status`, `model_loaded`, `total_vehicles` |

**`api/main.py`** — FastAPI application:
- Loads `models/knn_model.joblib` on startup via `lifespan`
- CORS middleware enabled (all origins)
- Image lookup: `CAR_IMAGES` (brand+model → Unsplash URL), `TYPE_IMAGES` (type → URL), `DEFAULT_IMAGE`

## Data Schema

The CSV `nepali_cars_knn_kathmandu_valley_1200.csv` contains these columns:

| Column | Type | Description |
|--------|------|-------------|
| `car_id` | str | Unique vehicle identifier |
| `brand` | str | Car brand (e.g., Toyota, Honda) |
| `model` | str | Car model (e.g., RAV4, Corolla) |
| `type` | str | Vehicle type (SUV, Sedan, Hatchback, etc.) |
| `year` | int | Manufacturing year |
| `price_per_day` | float | Daily rental price |
| `fuel_type` | str | Fuel type (Petrol, Diesel, Electric, etc.) |
| `seating_capacity` | int | Number of seats |
| `location` | str | Location in Kathmandu Valley |

## Model Artifacts

`models/knn_model.joblib` is a joblib dictionary containing:

| Key | Type | Description |
|-----|------|-------------|
| `knn_model` | `NearestNeighbors` | Fitted KNN model |
| `scaler` | `StandardScaler` | Fitted numerical scaler |
| `encoder` | `OneHotEncoder` | Fitted categorical encoder |
| `feature_columns` | `list[str]` | Ordered feature column names |
| `original_data` | `pd.DataFrame` | Original dataset |

## API Endpoints

Base URL: `http://localhost:8000`

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Health check — confirms model is loaded |
| POST | `/recommend/by-index` | Recommendations for a dataset row by index (`{"index": 100, "top_n": 5}`) |
| POST | `/recommend/by-vehicle` | Recommendations for a custom vehicle (full `VehicleInput` JSON + `top_n` query param) |
| GET | `/vehicles` | Paginated vehicle list (`?skip=0&limit=10`) |
| GET | `/docs` | Swagger UI documentation |
| GET | `/openapi.json` | OpenAPI schema |

### Example Requests

**By index:**
```bash
curl -X POST "http://localhost:8000/recommend/by-index" \
  -H "Content-Type: application/json" \
  -d '{"index": 100, "top_n": 5}'
```

**By vehicle attributes:**
```bash
curl -X POST "http://localhost:8000/recommend/by-vehicle?top_n=5" \
  -H "Content-Type: application/json" \
  -d '{"brand":"Toyota","model":"RAV4","type":"SUV","year":2022,"price_per_day":8000,"fuel_type":"Petrol","seating_capacity":5,"location":"Patan, Lalitpur"}'
```

**List vehicles:**
```bash
curl "http://localhost:8000/vehicles?skip=0&limit=10"
```

## Installation & Setup

```bash
# 1. Clone / enter the project
cd car-booking-ML

# 2. Install dependencies
pip install -r requirements.txt
```

`requirements.txt`:

```
pandas>=2.0
scikit-learn>=1.3
joblib>=1.3
fastapi>=0.110
uvicorn[standard]>=0.29
pydantic>=2.0
matplotlib>=3.7
seaborn>=0.13
```

## Usage

### 1. Train the model

```bash
python -m src.train
```

Outputs:
- Loads data, fits scaler/encoder, trains KNN
- Saves all artifacts to `models/knn_model.joblib`

### 2. Start the API server

```bash
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

Or run directly:

```bash
python -m api.main
```

### 3. Use the API

- Swagger docs: http://localhost:8000/docs
- Health check: http://localhost:8000/health

## Code Conventions & Format

- **Language:** Python 3.10+
- **Type hints:** Used throughout (`str | None`, `list[str]`, `tuple[...]`, etc.)
- **Docstrings:** Module-level and function-level docstrings present on all public functions
- **Imports:** Standard library → third-party → local (`src.config`, `src.preprocess`, `api.schemas`)
- **Path resolution:** `os.path.dirname(os.path.dirname(os.path.abspath(__file__)))` for project-root-relative paths
- **Model persistence:** `joblib.dump` / `joblib.load`
- **API framework:** FastAPI with Pydantic v2 schemas and `lifespan` context manager
- **Entry points:** `python -m src.train` for training; `uvicorn api.main:app` for serving

## How to Extend

1. **Add a new feature:** Update `NUMERICAL_FEATURES` / `CATEGORICAL_FEATURES` in `src/config.py`, retrain with `python -m src.train`.
2. **Change KNN settings:** Edit `N_NEIGHBORS`, `KNN_ALGORITHM`, `KNN_METRIC` in `src/config.py`.
3. **Add an API endpoint:** Add a route in `api/main.py` and a schema in `api/schemas.py`.
4. **Retrain with new data:** Replace `data/nepali_cars_knn_kathmandu_valley_1200.csv` and re-run training.
