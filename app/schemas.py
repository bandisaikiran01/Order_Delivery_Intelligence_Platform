"""Request validation (Pydantic) for the prediction endpoints.

The fields are exactly src.features.FEATURE_INPUT_COLUMNS, so the service passes the pipelines the same raw columns
that training used. prep_time_min is not accepted: the leakage register excludes it (it is not known when the
estimate is shown). Every field is required, and weather cannot be missing.
"""
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

City = Literal["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
Weather = Literal["clear", "rain", "heavy_rain"]
PaymentMode = Literal["upi", "card", "cod", "wallet"]


class OrderRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")        # unknown fields (for example prep_time_min) are rejected with 422

    restaurant_id: int = Field(ge=1, description="restaurant id; an id not seen in training gets frequency 0")
    order_ts: datetime = Field(description="order timestamp, ISO 8601, for example 2026-01-22T18:56:00")
    city: City
    items: int = Field(ge=1, le=100)
    order_value_inr: float = Field(gt=0, le=1_000_000)
    distance_km: float = Field(gt=0, le=100)
    rider_load: float = Field(ge=0, le=100)
    weather: Weather
    payment_mode: PaymentMode
    promo_used: Literal[0, 1]


class SupportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: str = Field(min_length=1, max_length=1000)