from pydantic import BaseModel, model_validator

from dhcc.models.experiment_input_observations import ExperimentInputObservations
from dhcc.models.experiment_input_profiles import ExperimentInputProfiles
from dhcc.models.experiment_input_scalars import ExperimentInputScalars
from dhcc.utils.constants import ERROR_TOL_EPS


class ExperimentInput(BaseModel):
    id: str

    scalars: ExperimentInputScalars
    profiles: ExperimentInputProfiles
    observations: ExperimentInputObservations

    @model_validator(mode="after")
    def check_lengths(self):
        if self.scalars.exp_duration != self.profiles.num_time_steps_in_days:
            raise ValueError(
                f"Duration of experiment ({self.scalars.exp_duration}) "
                f"does not match number of time steps in profiles "
                f"({self.profiles.num_time_steps_in_days})"
            )

        if self.observations.num_time_steps_in_days != self.profiles.num_time_steps_in_days:
            raise ValueError(
                f"Length of profiles ({self.profiles.num_time_steps_in_days}) "
                f"does not match length of observations "
                f"({self.observations.num_time_steps_in_days})"
            )

        return self

    @model_validator(mode="after")
    def check_temperature_profile(self):
        for i in range(self.profiles.num_time_steps_in_days + 1):
            if i < self.scalars.temperature_shift:
                if (
                    abs(self.profiles.temperature[i] - self.scalars.temperature_start)
                    > ERROR_TOL_EPS
                ):
                    raise ValueError(
                        f"temperature must be {self.scalars.temperature_start} for time step {i} "
                        f"smaller than temperature_shift {self.scalars.temperature_shift}"
                    )
            else:
                if abs(self.profiles.temperature[i] - self.scalars.temperature_end) > ERROR_TOL_EPS:
                    raise ValueError(
                        f"temperature must be {self.scalars.temperature_end} for time step {i} "
                        f"greater than or equal to "
                        f"temperature_shift {self.scalars.temperature_shift}"
                    )

        return self

    @model_validator(mode="after")
    def check_ph_profile(self):
        for i in range(self.profiles.num_time_steps_in_days + 1):
            if i < self.scalars.ph_shift:
                if abs(self.profiles.ph[i] - self.scalars.ph_start) > ERROR_TOL_EPS:
                    raise ValueError(
                        f"ph must be {self.scalars.ph_start} for time step {i} "
                        f"smaller than ph_shift {self.scalars.ph_shift}"
                    )
            else:
                if abs(self.profiles.ph[i] - self.scalars.ph_end) > ERROR_TOL_EPS:
                    raise ValueError(
                        f"ph must be {self.scalars.ph_end} for time step {i} "
                        f"greater than or equal to ph_shift {self.scalars.ph_shift}"
                    )
        return self

    @model_validator(mode="after")
    def check_feed_profiles(self):
        for i in range(self.profiles.num_time_steps_in_days + 1):
            if i < self.scalars.feed_start or i >= self.scalars.feed_end:
                if self.profiles.feed_glc[i] > ERROR_TOL_EPS:
                    raise ValueError(
                        f"feed_glc must be 0 for time step {i} "
                        f"smaller than feed_start {self.scalars.feed_start} "
                        f"or greater than or equal to feed_end {self.scalars.feed_end}"
                    )
                if self.profiles.feed_gln[i] > ERROR_TOL_EPS:
                    raise ValueError(
                        f"feed_gln must be 0 for time step {i} "
                        f"smaller than feed_start {self.scalars.feed_start} "
                        f"or greater than or equal to feed_end {self.scalars.feed_end}"
                    )

        return self
