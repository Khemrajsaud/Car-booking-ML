"""
FastAPI inference server for the Vehicle Recommendation System.

Run with:
    uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from contextlib import asynccontextmanager

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from src.config import KNN_MODEL_FILE
from src.preprocess import preprocess_single_record
from api.schemas import (
    VehicleInput,
    RecommendationResponse,
    RecommendByIndexRequest,
    VehicleRecommendation,
    HealthResponse,
)

# Real car images mapped by brand+model (Unsplash free-to-use URLs)
CAR_IMAGES = {
    # Toyota
    "toyota corolla": "https://images.unsplash.com/photo-1621007947382-bb3c3994e3fb?w=800&auto=format&fit=crop",
    "toyota camry": "https://images.unsplash.com/photo-1621007947382-bb3c3994e3fb?w=800&auto=format&fit=crop",
    "toyota rav4": "https://images.unsplash.com/photo-1568844293986-8d0400bd4745?w=800&auto=format&fit=crop",
    "toyota fortuner": "https://images.unsplash.com/photo-1559416523-140ddc3d238c?w=800&auto=format&fit=crop",
    "toyota hilux": "https://images.unsplash.com/photo-1558618666-fcd25c85cd64?w=800&auto=format&fit=crop",
    "toyota land cruiser": "https://images.unsplash.com/photo-1533473359331-0135ef1b58bf?w=800&auto=format&fit=crop",
    "toyota prius": "https://images.unsplash.com/photo-1544636331-e26879cd4d9b?w=800&auto=format&fit=crop",
    # Honda
    "honda civic": "https://images.unsplash.com/photo-1606664515524-ed2f786a0bd6?w=800&auto=format&fit=crop",
    "honda city": "https://images.unsplash.com/photo-1606664515524-ed2f786a0bd6?w=800&auto=format&fit=crop",
    "honda crv": "https://images.unsplash.com/photo-1568844293986-8d0400bd4745?w=800&auto=format&fit=crop",
    "honda cr-v": "https://images.unsplash.com/photo-1568844293986-8d0400bd4745?w=800&auto=format&fit=crop",
    "honda hrv": "https://images.unsplash.com/photo-1568844293986-8d0400bd4745?w=800&auto=format&fit=crop",
    "honda hr-v": "https://images.unsplash.com/photo-1568844293986-8d0400bd4745?w=800&auto=format&fit=crop",
    # Hyundai
    "hyundai creta": "https://images.unsplash.com/photo-1552519507-da3b142c6e3d?w=800&auto=format&fit=crop",
    "hyundai tucson": "https://images.unsplash.com/photo-1552519507-da3b142c6e3d?w=800&auto=format&fit=crop",
    "hyundai i20": "https://images.unsplash.com/photo-1541899481282-d53bffe3c35d?w=800&auto=format&fit=crop",
    "hyundai elantra": "https://images.unsplash.com/photo-1541899481282-d53bffe3c35d?w=800&auto=format&fit=crop",
    "hyundai ioniq": "https://images.unsplash.com/photo-1593941707882-a5bba14938c7?w=800&auto=format&fit=crop",
    # Kia
    "kia seltos": "https://images.unsplash.com/photo-1552519507-da3b142c6e3d?w=800&auto=format&fit=crop",
    "kia sportage": "https://images.unsplash.com/photo-1552519507-da3b142c6e3d?w=800&auto=format&fit=crop",
    "kia sonet": "https://images.unsplash.com/photo-1541899481282-d53bffe3c35d?w=800&auto=format&fit=crop",
    "kia ev6": "https://images.unsplash.com/photo-1593941707882-a5bba14938c7?w=800&auto=format&fit=crop",
    # Suzuki
    "suzuki swift": "https://images.unsplash.com/photo-1541899481282-d53bffe3c35d?w=800&auto=format&fit=crop",
    "suzuki vitara": "https://images.unsplash.com/photo-1552519507-da3b142c6e3d?w=800&auto=format&fit=crop",
    "suzuki ertiga": "https://images.unsplash.com/photo-1559416523-140ddc3d238c?w=800&auto=format&fit=crop",
    "suzuki jimny": "https://images.unsplash.com/photo-1558618666-fcd25c85cd64?w=800&auto=format&fit=crop",
    # Nissan
    "nissan x-trail": "https://images.unsplash.com/photo-1533473359331-0135ef1b58bf?w=800&auto=format&fit=crop",
    "nissan xtrail": "https://images.unsplash.com/photo-1533473359331-0135ef1b58bf?w=800&auto=format&fit=crop",
    "nissan leaf": "https://images.unsplash.com/photo-1593941707882-a5bba14938c7?w=800&auto=format&fit=crop",
    "nissan patrol": "https://images.unsplash.com/photo-1533473359331-0135ef1b58bf?w=800&auto=format&fit=crop",
    # BYD
    "byd atto 3": "https://images.unsplash.com/photo-1593941707882-a5bba14938c7?w=800&auto=format&fit=crop",
    "byd seal": "https://images.unsplash.com/photo-1593941707882-a5bba14938c7?w=800&auto=format&fit=crop",
    "byd han": "https://images.unsplash.com/photo-1593941707882-a5bba14938c7?w=800&auto=format&fit=crop",
    # MG
    "mg zs": "https://images.unsplash.com/photo-1552519507-da3b142c6e3d?w=800&auto=format&fit=crop",
    "mg hs": "https://images.unsplash.com/photo-1552519507-da3b142c6e3d?w=800&auto=format&fit=crop",
    "mg 5": "https://images.unsplash.com/photo-1621007947382-bb3c3994e3fb?w=800&auto=format&fit=crop",
    # Mitsubishi
    "mitsubishi outlander": "https://images.unsplash.com/photo-1533473359331-0135ef1b58bf?w=800&auto=format&fit=crop",
    "mitsubishi pajero": "https://images.unsplash.com/photo-1533473359331-0135ef1b58bf?w=800&auto=format&fit=crop",
    "mitsubishi eclipse cross": "https://images.unsplash.com/photo-1552519507-da3b142c6e3d?w=800&auto=format&fit=crop",
}

# Fallback images by car type
TYPE_IMAGES = {
    "suv": "https://images.unsplash.com/photo-1533473359331-0135ef1b58bf?w=800&auto=format&fit=crop",
    "sedan": "https://images.unsplash.com/photo-1621007947382-bb3c3994e3fb?w=800&auto=format&fit=crop",
    "hatchback": "https://images.unsplash.com/photo-1541899481282-d53bffe3c35d?w=800&auto=format&fit=crop",
    "mpv": "https://images.unsplash.com/photo-1559416523-140ddc3d238c?w=800&auto=format&fit=crop",
    "pickup": "https://images.unsplash.com/photo-1558618666-fcd25c85cd64?w=800&auto=format&fit=crop",
    "electric": "https://images.unsplash.com/photo-1593941707882-a5bba14938c7?w=800&auto=format&fit=crop",
    "luxury": "https://images.unsplash.com/photo-1544636331-e26879cd4d9b?w=800&auto=format&fit=crop",
    "crossover": "https://images.unsplash.com/photo-1552519507-da3b142c6e3d?w=800&auto=format&fit=crop",
}

DEFAULT_IMAGE = "https://images.unsplash.com/photo-1494976388531-d1058494cdd8?w=800&auto=format&fit=crop"


def get_real_image(brand: str, model: str, car_type: str = "") -> str:
    """Return a real car image URL based on brand+model lookup."""
    key = f"{brand} {model}".lower().strip()
    if key in CAR_IMAGES:
        return CAR_IMAGES[key]
    # Try brand only partial match
    for k, v in CAR_IMAGES.items():
        if brand.lower() in k:
            return v
    # Fallback to type
    type_key = car_type.lower().strip()
    return TYPE_IMAGES.get(type_key, DEFAULT_IMAGE)


# ── Global state ──────────────────────────────────────────────────────────────
knn_model = None
scaler = None
encoder = None
feature_columns = None
original_df = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global knn_model, scaler, encoder, feature_columns, original_df

    print("Loading model bundle …")
    model_bundle = joblib.load(KNN_MODEL_FILE)
    knn_model = model_bundle['knn_model']
    scaler = model_bundle['scaler']
    encoder = model_bundle['encoder']
    feature_columns = model_bundle['feature_columns']
    original_df = model_bundle['original_data']
    print(f"Model loaded. Dataset has {len(original_df)} vehicles.")

    yield
    print("Shutting down …")


app = FastAPI(
    title="Vehicle Recommendation API",
    description="KNN-based vehicle recommendation system",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Health check ──────────────────────────────────────────────────────────────
@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(
        status="ok",
        model_loaded=knn_model is not None,
        total_vehicles=len(original_df) if original_df is not None else 0,
    )


# ── Recommend by dataset index ────────────────────────────────────────────────
@app.post("/recommend/by-index", response_model=RecommendationResponse)
def recommend_by_index(req: RecommendByIndexRequest):
    if req.index >= len(original_df):
        raise HTTPException(
            status_code=400,
            detail=f"Index {req.index} out of range (max {len(original_df) - 1})",
        )

    query_record = original_df.iloc[req.index].to_dict()
    query_features = preprocess_single_record(query_record, scaler, encoder, feature_columns)

    n = min(req.top_n + 1, len(original_df))
    distances, indices = knn_model.kneighbors(query_features.values, n_neighbors=n)

    recommendations = _build_recommendations(distances, indices, skip_index=req.index)
    return RecommendationResponse(
        query=query_record,
        recommendations=recommendations[: req.top_n],
    )


# ── Recommend by vehicle attributes ──────────────────────────────────────────
@app.post("/recommend/by-vehicle", response_model=RecommendationResponse)
def recommend_by_vehicle(vehicle: VehicleInput, top_n: int = 5):
    record = {
        "brand": vehicle.brand,
        "model": vehicle.model,
        "type": vehicle.type,
        "year": vehicle.year,
        "price_per_day": vehicle.price_per_day,
        "fuel_type": vehicle.fuel_type,
        "seating_capacity": vehicle.seating_capacity,
        "location": vehicle.location,
    }

    try:
        query_features = preprocess_single_record(record, scaler, encoder, feature_columns)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Preprocessing error: {e}")

    n = min(top_n, len(original_df))
    distances, indices = knn_model.kneighbors(query_features.values, n_neighbors=n)

    recommendations = _build_recommendations(distances, indices)
    return RecommendationResponse(
        query=record,
        recommendations=recommendations[:top_n],
    )


# ── List sample vehicles ──────────────────────────────────────────────────────
@app.get("/vehicles")
def list_vehicles(skip: int = 0, limit: int = 10000):
    subset = original_df.iloc[skip: skip + limit]
    return {
        "total": len(original_df),
        "skip": skip,
        "limit": limit,
        "vehicles": subset.reset_index().rename(columns={"index": "row_index"}).to_dict(orient="records"),
    }


# ── Helpers ───────────────────────────────────────────────────────────────────
def _build_recommendations(
    distances: np.ndarray,
    indices: np.ndarray,
    skip_index: int | None = None,
) -> list[VehicleRecommendation]:
    results: list[VehicleRecommendation] = []
    for dist, idx in zip(distances.flatten(), indices.flatten()):
        if idx == skip_index:
            continue
        row = original_df.iloc[idx]
        brand = row["brand"]
        model = row["model"]
        car_type = row.get("type", "")

        # Always use real image — ignore fake CSV image URLs
        real_image = get_real_image(brand, model, car_type)

        results.append(
            VehicleRecommendation(
                index=int(idx),
                distance=round(float(dist), 4),
                car_id=row["car_id"],
                brand=brand,
                model=model,
                type=car_type,
                year=int(row["year"]),
                price_per_day=float(row["price_per_day"]),
                fuel_type=row["fuel_type"],
                seating_capacity=int(row["seating_capacity"]),
                location=row["location"],
                image=real_image,
            )
        )
    return results


if __name__ == "__main__":
    import uvicorn
    print("\n" + "=" * 50)
    print("🚀 Starting FastAPI Server...")
    print("📌 API Documentation: http://localhost:8000/docs")
    print("📌 Health Check: http://localhost:8000/health")
    print("=" * 50 + "\n")
    uvicorn.run(app, host="0.0.0.0", port=8000)
