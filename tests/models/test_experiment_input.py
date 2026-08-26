import pytest
from pydantic import ValidationError

from dhcc.models import (
    ExperimentInput,
    ExperimentInputObservations,
    ExperimentInputProfiles,
    ExperimentInputScalars,
)
from dhcc.utils.constants import INITIAL_AMM, INITIAL_LAC, INITIAL_LYSED

# The following valid data is taken from Experiment 1 in the training data.
# See <project-root>/data/training-data/train_data.csv


@pytest.fixture
def valid_scalars_data():
    return {
        "feed_start": 2,
        "feed_end": 10,
        "feed_rate_glc": 5.656565657,
        "feed_rate_gln": 6.818181818,
        "ph_start": 6.808080808,
        "ph_end": 6.47979798,
        "ph_shift": 9,
        "temperature_start": 37.28282828,
        "temperature_end": 35.07070707,
        "temperature_shift": 13,
        "stir": 224.2424242,
        "do": 43.38383838,
        "exp_duration": 10,
    }


@pytest.fixture
def valid_profiles_data():
    return {
        "num_time_steps_in_days": 10,
        "temperature": [37.28282828] * 11,
        "ph": [6.808080808] * 9 + [6.47979798] * 2,
        "feed_glc": [0] * 2 + [5.656565657] * 8 + [0] * 1,
        "feed_gln": [0] * 2 + [6.818181818] * 8 + [0] * 1,
    }


@pytest.fixture
def valid_observations_data():
    return {
        "num_time_steps_in_days": 10,
        "vcd": [
            1.682643906,
            3.617720878,
            6.431878647,
            10.27905689,
            14.88896528,
            20.38103208,
            25.0909401,
            29.90488883,
            33.14127844,
            35.73271222,
            36.98818413,
        ],
        "glc": [
            2.853045014,
            2.290198509,
            0.752652131,
            4.276583494,
            7.350099879,
            9.334739765,
            11.27994351,
            12.30731437,
            13.22228907,
            14.4832133,
            14.65789638,
        ],
        "gln": [
            6.005418096,
            3.598474511,
            0.481755812,
            2.516062005,
            3.471558382,
            2.276477184,
            0,
            0.215090913,
            0,
            0.054896996,
            0.073529303,
        ],
        "amm": [
            0.1,
            0.324724121,
            0.687781297,
            0.972870842,
            1.322926891,
            2.076308714,
            2.60222459,
            3.061759652,
            3.422662881,
            4.041571398,
            4.063493261,
        ],
        "lac": [
            0.1,
            1.348831424,
            3.065268241,
            4.196026669,
            4.84531018,
            5.821097654,
            5.316202598,
            4.738686645,
            4.656296366,
            4.504411626,
            4.828034561,
        ],
        "lysed": [
            0,
            0.002831096,
            0.000883651,
            0,
            0.000218394,
            0.019369326,
            0.031804664,
            0.053997004,
            0.105815399,
            0.154412981,
            0.282538448,
        ],
    }


@pytest.mark.parametrize("profile_param_name", ["temperature", "ph", "feed_glc", "feed_gln"])
def test_profiles_length_mismatch(valid_profiles_data, profile_param_name):
    invalid_data = valid_profiles_data.copy()
    invalid_data[profile_param_name] = [1.0, 2.0]  # length 2 instead of 11
    with pytest.raises(ValidationError) as exc_info:
        ExperimentInputProfiles(**invalid_data)
    assert profile_param_name in str(exc_info.value)


@pytest.mark.parametrize("obs_param_name", ["vcd", "glc", "gln", "amm", "lac", "lysed"])
def test_observations_length_mismatch(valid_observations_data, obs_param_name):
    invalid_data = valid_observations_data.copy()
    invalid_data[obs_param_name] = [1.0]  # length 1 instead of 11
    with pytest.raises(ValidationError) as exc_info:
        ExperimentInputObservations(**invalid_data)
    assert obs_param_name in str(exc_info.value)


def test_experiment_input_duration_profile_mismatch(
    valid_scalars_data, valid_profiles_data, valid_observations_data
):
    valid_scalars_data["exp_duration"] = 5  # Mismatch with profile num_time_steps_in_days (10)
    with pytest.raises(ValidationError) as exc_info:
        ExperimentInput(
            id="exp-err-1",
            scalars=ExperimentInputScalars(**valid_scalars_data),
            profiles=ExperimentInputProfiles(**valid_profiles_data),
            observations=ExperimentInputObservations(**valid_observations_data),
        )
    assert "Duration of experiment" in str(exc_info.value)


def test_experiment_input_observations_profile_mismatch(
    valid_scalars_data, valid_profiles_data, valid_observations_data
):
    valid_observations_data["num_time_steps_in_days"] = 5
    valid_observations_data["vcd"] = [1.0] * 6
    valid_observations_data["glc"] = [1.0] * 6
    valid_observations_data["gln"] = [1.0] * 6
    valid_observations_data["amm"] = [INITIAL_AMM] * 6
    valid_observations_data["lac"] = [INITIAL_LAC] * 6
    valid_observations_data["lysed"] = [INITIAL_LYSED] * 6

    with pytest.raises(ValidationError) as exc_info:
        ExperimentInput(
            id="exp-err-2",
            scalars=ExperimentInputScalars(**valid_scalars_data),
            profiles=ExperimentInputProfiles(**valid_profiles_data),
            observations=ExperimentInputObservations(**valid_observations_data),
        )
    assert "Length of profiles" in str(exc_info.value)


# --- Temperature Profile Tests ---


def test_temperature_profile_invalid_before_shift(
    valid_scalars_data, valid_profiles_data, valid_observations_data
):
    # temperature_shift is 13; set index 0 to differ from temperature_start
    valid_profiles_data["temperature"][0] = 99.0
    with pytest.raises(ValidationError) as exc_info:
        ExperimentInput(
            id="exp-temp-err-1",
            scalars=ExperimentInputScalars(**valid_scalars_data),
            profiles=ExperimentInputProfiles(**valid_profiles_data),
            observations=ExperimentInputObservations(**valid_observations_data),
        )
    assert "temperature must be" in str(exc_info.value)


def test_temperature_profile_invalid_after_shift(
    valid_scalars_data, valid_profiles_data, valid_observations_data
):
    # Set temperature_shift to 5 so index 5 is >= temperature_shift
    valid_scalars_data["temperature_shift"] = 5
    with pytest.raises(ValidationError) as exc_info:
        ExperimentInput(
            id="exp-temp-err-2",
            scalars=ExperimentInputScalars(**valid_scalars_data),
            profiles=ExperimentInputProfiles(**valid_profiles_data),
            observations=ExperimentInputObservations(**valid_observations_data),
        )
    assert "temperature must be" in str(exc_info.value)


# --- pH Profile Tests ---


def test_ph_profile_invalid_before_shift(
    valid_scalars_data, valid_profiles_data, valid_observations_data
):
    # ph_shift is 9; set index 0 (before ph_shift) to differ from ph_start
    valid_profiles_data["ph"][0] = 99.0
    with pytest.raises(ValidationError) as exc_info:
        ExperimentInput(
            id="exp-ph-err-1",
            scalars=ExperimentInputScalars(**valid_scalars_data),
            profiles=ExperimentInputProfiles(**valid_profiles_data),
            observations=ExperimentInputObservations(**valid_observations_data),
        )
    assert "ph must be" in str(exc_info.value)


def test_ph_profile_invalid_after_shift(
    valid_scalars_data, valid_profiles_data, valid_observations_data
):
    # ph_shift is 9; set index 9 (>= ph_shift) to differ from ph_end
    valid_profiles_data["ph"][9] = 99.0
    with pytest.raises(ValidationError) as exc_info:
        ExperimentInput(
            id="exp-ph-err-2",
            scalars=ExperimentInputScalars(**valid_scalars_data),
            profiles=ExperimentInputProfiles(**valid_profiles_data),
            observations=ExperimentInputObservations(**valid_observations_data),
        )
    assert "ph must be" in str(exc_info.value)


# --- Feed Profile Tests ---


@pytest.mark.parametrize("feed_key", ["feed_glc", "feed_gln"])
def test_feed_profile_non_zero_before_feed_start(
    valid_scalars_data, valid_profiles_data, valid_observations_data, feed_key
):
    # feed_start is 2; set index 0 (before feed_start) to a non-zero value > _EPSILON
    valid_profiles_data[feed_key][0] = 1.0
    with pytest.raises(ValidationError) as exc_info:
        ExperimentInput(
            id="exp-feed-err-1",
            scalars=ExperimentInputScalars(**valid_scalars_data),
            profiles=ExperimentInputProfiles(**valid_profiles_data),
            observations=ExperimentInputObservations(**valid_observations_data),
        )
    assert f"{feed_key} must be 0" in str(exc_info.value)


@pytest.mark.parametrize("feed_key", ["feed_glc", "feed_gln"])
def test_feed_profile_non_zero_after_feed_end(
    valid_scalars_data, valid_profiles_data, valid_observations_data, feed_key
):
    # feed_end is 10; set index 10 (equal to feed_end) to a non-zero value > _EPSILON
    valid_profiles_data[feed_key][10] = 1.0

    with pytest.raises(ValidationError) as exc_info:
        ExperimentInput(
            id="exp-feed-err-2",
            scalars=ExperimentInputScalars(**valid_scalars_data),
            profiles=ExperimentInputProfiles(**valid_profiles_data),
            observations=ExperimentInputObservations(**valid_observations_data),
        )
    assert f"{feed_key} must be 0" in str(exc_info.value)


# --- Initial Conditions for Observations Tests ---


@pytest.mark.parametrize(
    "obs_key, expected_str",
    [
        ("amm", "Initial amm must be"),
        ("lac", "Initial lac must be"),
        ("lysed", "Initial lysed must be"),
    ],
)
def test_initial_conditions_for_observations_invalid(
    valid_observations_data, obs_key, expected_str
):
    valid_observations_data[obs_key][0] = 99.0
    with pytest.raises(ValidationError) as exc_info:
        ExperimentInputObservations(**valid_observations_data)
    assert expected_str in str(exc_info.value)
