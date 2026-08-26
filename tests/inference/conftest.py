import pytest

from dhcc.models import (
    ExperimentInput,
    ExperimentInputObservations,
    ExperimentInputProfiles,
    ExperimentInputScalars,
)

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


@pytest.fixture
def sample_experiment_input(valid_scalars_data, valid_profiles_data, valid_observations_data):
    return ExperimentInput(
        id="sample-exp",
        scalars=ExperimentInputScalars(**valid_scalars_data),
        profiles=ExperimentInputProfiles(**valid_profiles_data),
        observations=ExperimentInputObservations(**valid_observations_data),
    )
