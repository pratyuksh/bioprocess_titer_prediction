import logging
import os
from pathlib import Path

logging.basicConfig(level=logging.INFO)


PROJECT_ROOT_DIR = Path(os.path.dirname(__file__)).parent.parent

PREDICTOR_MODELS_DIR = PROJECT_ROOT_DIR / "bin"
