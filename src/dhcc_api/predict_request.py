
from pydantic import BaseModel, model_validator

_REQUIRED_KEYS = {
    "Z:FeedStart",
    "Z:FeedEnd",
    "Z:FeedRateGlc",
    "Z:FeedRateGln",
    "Z:phStart",
    "Z:phEnd",
    "Z:phShift",
    "Z:tempStart",
    "Z:tempEnd",
    "Z:tempShift",
    "Z:Stir",
    "Z:DO",
    "Z:ExpDuration",
    "W:temp",
    "W:pH",
    "W:FeedGlc",
    "W:FeedGln",
    "X:VCD",
    "X:Glc",
    "X:Gln",
    "X:Amm",
    "X:Lac",
    "X:Lysed",
}


class PredictRequest(BaseModel):
    """Request schema for prediction."""

    timestamps: list[float]
    values: dict[str, list[float]]

    @model_validator(mode="after")
    def check_required_keys(self):
        missing_keys = _REQUIRED_KEYS - set(self.values.keys())
        if missing_keys:
            raise ValueError(f"Missing required keys: {', '.join(missing_keys)}")
        return self

    @model_validator(mode="after")
    def check_key_values_lengths(self):
        all_keys_list = self.values.keys()

        scalar_keys = [key for key in all_keys_list if key.startswith("Z:")]
        input_profile_keys = [key for key in all_keys_list if key.startswith("W:")]
        observation_keys = [key for key in all_keys_list if key.startswith("X:")]

        for key in scalar_keys:
            if len(self.values[key]) != 1:
                raise ValueError(f"{key} scalar value does not match the expected single entry")

        for key in input_profile_keys:
            if len(self.values[key]) != len(self.timestamps):
                raise ValueError(f"{key} input profile does not match the number of timestamps")

        for key in observation_keys:
            if len(self.values[key]) != len(self.timestamps):
                raise ValueError(f"{key} observation does not match the number of timestamps")

        return self
