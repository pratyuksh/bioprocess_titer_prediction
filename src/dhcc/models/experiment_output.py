from pydantic import BaseModel


class ExperimentOutput(BaseModel):
    id: str
    output_time_step_in_days: int
    titer_val: float
