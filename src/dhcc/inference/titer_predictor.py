import logging
from pathlib import Path

import joblib
from sklearn.pipeline import Pipeline

from dhcc import PREDICTOR_MODELS_DIR
from dhcc.inference.base_predictor import BasePredictor
from dhcc.inference.titer_feature_extractor import TiterFeatureExtractor
from dhcc.models import ExperimentInput, ExperimentOutput

logger = logging.getLogger(__name__)


class TiterPredictor(BasePredictor[ExperimentInput, ExperimentOutput]):
    """
    Predicts the final titer value for a bioreactor experiment.

    This predictor extracts a fixed set of features from the provided experiment
    profiles and observations, and feeds them into a pre-trained regression model.
    """

    _model_file_path: Path
    _model: Pipeline

    _feature_extractor: TiterFeatureExtractor

    def __init__(self, model_file_name: str, feature_extractor: TiterFeatureExtractor):
        self._model_file_path = PREDICTOR_MODELS_DIR / model_file_name
        self._model = self._load_model(model_file_path=self._model_file_path)
        self._feature_extractor = feature_extractor

    def predict(self, input_data: ExperimentInput) -> ExperimentOutput:
        """
        Predict the titer value based on experiment input data.

        Args:
            input_data (ExperimentInput): The complete experiment data including
                scalars, profiles, and observations.

        Returns:
            ExperimentOutput: The prediction output containing the predicted titer value.
        """
        logger.info("Extracting features from input data")
        features = self._feature_extractor.extract(input_data)

        logger.info("Predicting using model")
        titer_pred = self._model.predict(features)

        return ExperimentOutput(
            id=input_data.id,
            output_time_step_in_days=input_data.scalars.exp_duration,
            titer_val=float(titer_pred[0]),
        )

    @staticmethod
    def _load_model(model_file_path: Path) -> Pipeline:
        logger.info("Loading model '%s'", model_file_path.name)
        return joblib.load(model_file_path)

    @property
    def model(self) -> Pipeline:
        """
        Get the underlying scikit-learn regression model.

        Returns:
            Pipeline: The loaded scikit-learn model instance.
        """
        return self._model
