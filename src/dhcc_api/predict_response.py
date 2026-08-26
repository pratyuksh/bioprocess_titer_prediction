from pydantic import BaseModel


class PredictResponse(BaseModel):
    """Response schema for prediction."""

    id: str
    output_time_step_in_days: int
    titer_predicted_val: float
