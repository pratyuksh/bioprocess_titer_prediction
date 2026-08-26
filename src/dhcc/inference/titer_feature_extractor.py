import logging

import numpy as np
from numpy.typing import NDArray

from dhcc.inference.utils.features import ExpFeaturesEnum
from dhcc.models import ExperimentInput

logger = logging.getLogger(__name__)


class TiterFeatureExtractor:
    """
    Extract features from experiment input for titer prediction
    """

    def extract(self, input_data: ExperimentInput) -> NDArray:
        """
        Extract features from experiment input data.

        Args:
            input_data (ExperimentInput): The complete experiment data including
                scalars, profiles, and observations.

        Returns:
            NDArray: The extracted features.
        """
        logger.info("Extracting features from input data")

        vcd = input_data.observations.vcd
        amm = input_data.observations.amm

        features_dict = {
            ExpFeaturesEnum.EXP_DURATION: input_data.scalars.exp_duration,
            ExpFeaturesEnum.IVCD: _calculate_ivcd(vcd),
            ExpFeaturesEnum.VCD_MAX: max(vcd),
            ExpFeaturesEnum.VCD_MAX_INDEX: vcd.index(max(vcd)),
            ExpFeaturesEnum.LYSED_END: input_data.observations.lysed[-1],
            ExpFeaturesEnum.TOTAL_FEED_GLC: sum(input_data.profiles.feed_glc),
            ExpFeaturesEnum.TOTAL_FEED_GLN: sum(input_data.profiles.feed_gln),
            ExpFeaturesEnum.GLC_MIN: min(input_data.observations.glc),
            ExpFeaturesEnum.GLC_MAX: max(input_data.observations.glc),
            ExpFeaturesEnum.GLC_END: input_data.observations.glc[-1],
            ExpFeaturesEnum.GLN_MIN: min(input_data.observations.gln),
            ExpFeaturesEnum.GLN_MAX: max(input_data.observations.gln),
            ExpFeaturesEnum.GLN_END: input_data.observations.gln[-1],
            ExpFeaturesEnum.AMM_MAX: max(amm),
            ExpFeaturesEnum.AMM_MAX_INDEX: amm.index(max(amm)),
            ExpFeaturesEnum.LAC_END: input_data.observations.lac[-1],
            ExpFeaturesEnum.TEMP_START: input_data.scalars.temperature_start,
            ExpFeaturesEnum.TEMP_END: input_data.scalars.temperature_end,
            ExpFeaturesEnum.TEMP_SHIFT: input_data.scalars.temperature_shift,
            ExpFeaturesEnum.PH_START: input_data.scalars.ph_start,
            ExpFeaturesEnum.PH_END: input_data.scalars.ph_end,
            ExpFeaturesEnum.PH_SHIFT: input_data.scalars.ph_shift,
            ExpFeaturesEnum.STIR: input_data.scalars.stir,
            ExpFeaturesEnum.DO: input_data.scalars.do,
        }

        return np.array([features_dict[feature] for feature in ExpFeaturesEnum]).reshape(1, -1)


def _calculate_ivcd(vcd: list[float]) -> float:
    """
    Calculate integral of VCD using trapezoidal rule.

    Args:
        vcd (list[float]): The VCD values.

    Returns:
        float: The integral of VCD.
    """
    return sum([(vcd[i] + vcd[i + 1]) / 2.0 for i in range(len(vcd) - 1)])
