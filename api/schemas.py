"""
Pydantic schemas for the FastAPI vehicle recommendation API.
"""

from pydantic import BaseModel, Field


class VehicleInput(BaseModel):
    """Input schema – describes a single car for which to get recommendations."""

    brand: str = Field(..., example="Toyota")
    model: str = Field(..., example="RAV4")
    type: str = Field(..., example="SUV")
    year: int = Field(..., example=2022)
    price_per_day: float = Field(..., example=8000)
    fuel_type: str = Field(..., example="Petrol")
    seating_capacity: int = Field(..., example=5)
    location: str = Field(..., example="Patan, Lalitpur")


class VehicleRecommendation(BaseModel):
    """A single recommended vehicle."""

    index: int
    distance: float
    car_id: str
    brand: str
    model: str
    type: str
    year: int
    price_per_day: float
    fuel_type: str
    seating_capacity: int
    location: str
    image: str | None = None


class RecommendationResponse(BaseModel):
    """API response wrapping a list of recommendations."""

    query: dict
    recommendations: list[VehicleRecommendation]


class RecommendByIndexRequest(BaseModel):
    """Request schema for recommendation by dataset index."""

    index: int = Field(..., ge=0, description="Row index in the original dataset")
    top_n: int = Field(5, ge=1, le=20, description="Number of recommendations")


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    total_vehicles: int
