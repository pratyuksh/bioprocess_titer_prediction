import math

import pytest

from dhcc.inference.titer_feature_extractor import TiterFeatureExtractor
from dhcc.inference.titer_predictor import TiterPredictor
from dhcc.models import ExperimentInput


@pytest.fixture
def titer_predictor() -> TiterPredictor:
    return TiterPredictor(
        model_file_name="ridge_model_v1.0.joblib", feature_extractor=TiterFeatureExtractor()
    )


def test_model_loads_correctly(titer_predictor: TiterPredictor):
    assert titer_predictor.model is not None

    n_features = titer_predictor.model.n_features_in_
    assert n_features == 24


def test_prediction_run(
    titer_predictor: TiterPredictor,
    sample_experiment_input: ExperimentInput,
):
    output_data = titer_predictor.predict(sample_experiment_input)
    assert output_data.id == sample_experiment_input.id
    assert output_data.output_time_step_in_days == sample_experiment_input.scalars.exp_duration
    assert not math.isnan(output_data.titer_val)
