
from pydantic import BaseModel, model_validator


class ExperimentInputProfiles(BaseModel):
    num_time_steps_in_days: int

    temperature: list[float]
    ph: list[float]
    feed_glc: list[float]
    feed_gln: list[float]

    @model_validator(mode="after")
    def check_lengths(self):
        if len(self.temperature) != self.num_time_steps_in_days + 1:
            raise ValueError(
                f"Length of temperature profile ({len(self.temperature)}) "
                f"does not match num_time_steps_in_days + 1 ({self.num_time_steps_in_days + 1})"
            )

        if len(self.ph) != self.num_time_steps_in_days + 1:
            raise ValueError(
                f"Length of ph profile ({len(self.ph)}) "
                f"does not match num_time_steps_in_days + 1 ({self.num_time_steps_in_days + 1})"
            )

        if len(self.feed_glc) != self.num_time_steps_in_days + 1:
            raise ValueError(
                f"Length of feed_glc profile ({len(self.feed_glc)}) "
                f"does not match num_time_steps_in_days + 1 ({self.num_time_steps_in_days + 1})"
            )

        if len(self.feed_gln) != self.num_time_steps_in_days + 1:
            raise ValueError(
                f"Length of feed_gln profile ({len(self.feed_gln)}) "
                f"does not match num_time_steps_in_days ({self.num_time_steps_in_days})"
            )

        return self
