
from pydantic import BaseModel, field_validator, model_validator

from dhcc.utils.constants import ERROR_TOL_EPS, INITIAL_AMM, INITIAL_LAC, INITIAL_LYSED


class ExperimentInputObservations(BaseModel):
    num_time_steps_in_days: int

    vcd: list[float]
    glc: list[float]
    gln: list[float]
    amm: list[float]
    lac: list[float]
    lysed: list[float]

    @model_validator(mode="after")
    def check_lengths(self):
        if len(self.vcd) != self.num_time_steps_in_days + 1:
            raise ValueError(
                f"Length of vcd observations ({len(self.vcd)}) "
                f"does not match num_time_steps_in_days + 1 ({self.num_time_steps_in_days + 1})"
            )

        if len(self.glc) != self.num_time_steps_in_days + 1:
            raise ValueError(
                f"Length of glc observations ({len(self.glc)}) "
                f"does not match num_time_steps_in_days + 1 ({self.num_time_steps_in_days + 1})"
            )

        if len(self.gln) != self.num_time_steps_in_days + 1:
            raise ValueError(
                f"Length of gln observations ({len(self.gln)}) "
                f"does not match num_time_steps_in_days + 1 ({self.num_time_steps_in_days + 1})"
            )

        if len(self.amm) != self.num_time_steps_in_days + 1:
            raise ValueError(
                f"Length of amm observations ({len(self.amm)}) "
                f"does not match num_time_steps_in_days + 1 ({self.num_time_steps_in_days + 1})"
            )

        if len(self.lac) != self.num_time_steps_in_days + 1:
            raise ValueError(
                f"Length of lac observations ({len(self.lac)}) "
                f"does not match num_time_steps_in_days + 1 ({self.num_time_steps_in_days + 1})"
            )

        if len(self.lysed) != self.num_time_steps_in_days + 1:
            raise ValueError(
                f"Length of lysed observations ({len(self.lysed)}) "
                f"does not match num_time_steps_in_days + 1 ({self.num_time_steps_in_days + 1})"
            )

        return self

    @field_validator("amm")
    @classmethod
    def check_initial_amm(cls, amm: list[float]) -> list[float]:
        if abs(amm[0] - INITIAL_AMM) > ERROR_TOL_EPS:
            raise ValueError(f"Initial amm must be {INITIAL_AMM}, got {amm[0]}")
        return amm

    @field_validator("lac")
    @classmethod
    def check_initial_lac(cls, lac: list[float]) -> list[float]:
        if abs(lac[0] - INITIAL_LAC) > ERROR_TOL_EPS:
            raise ValueError(f"Initial lac must be {INITIAL_LAC}, got {lac[0]}")
        return lac

    @field_validator("lysed")
    @classmethod
    def check_initial_lysed(cls, lysed: list[float]) -> list[float]:
        if abs(lysed[0] - INITIAL_LYSED) > ERROR_TOL_EPS:
            raise ValueError(f"Initial lysed must be {INITIAL_LYSED}, got {lysed[0]}")
        return lysed
