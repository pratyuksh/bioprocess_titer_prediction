from pydantic import BaseModel


class ExperimentInputScalars(BaseModel):
    feed_start: int
    feed_end: int

    feed_rate_glc: float
    feed_rate_gln: float

    ph_start: float
    ph_end: float
    ph_shift: int

    temperature_start: float
    temperature_end: float
    temperature_shift: int

    stir: float
    do: float
    exp_duration: int
