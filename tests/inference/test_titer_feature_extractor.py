import numpy as np
import pytest

from dhcc.inference.titer_feature_extractor import TiterFeatureExtractor
from dhcc.inference.utils.features import ExpFeaturesEnum
from dhcc.models import (
    ExperimentInput,
    ExperimentInputObservations,
    ExperimentInputProfiles,
    ExperimentInputScalars,
)

_ABS_ERR_TOL = 1e-8


def _calculate_ivcd(vcd: list[float]) -> float:
    return sum([(vcd[i] + vcd[i + 1]) / 2.0 for i in range(len(vcd) - 1)])


@pytest.fixture
def titer_feature_extractor() -> TiterFeatureExtractor:
    return TiterFeatureExtractor()


def test_features_extracted_correctly(
    titer_feature_extractor: TiterFeatureExtractor,
    valid_scalars_data,
    valid_profiles_data,
    valid_observations_data,
):
    input_data = ExperimentInput(
        id="sample-exp",
        scalars=ExperimentInputScalars(**valid_scalars_data),
        profiles=ExperimentInputProfiles(**valid_profiles_data),
        observations=ExperimentInputObservations(**valid_observations_data),
    )
    features = titer_feature_extractor.extract(input_data)

    assert features.shape[1] == 24
    assert features.shape[0] == 1

    assert features[0][ExpFeaturesEnum.EXP_DURATION.value] == pytest.approx(
        valid_scalars_data["exp_duration"], abs=_ABS_ERR_TOL
    )

    # VCD
    assert features[0][ExpFeaturesEnum.IVCD.value] == pytest.approx(
        _calculate_ivcd(valid_observations_data["vcd"]), abs=_ABS_ERR_TOL
    )
    assert features[0][ExpFeaturesEnum.VCD_MAX.value] == pytest.approx(
        np.max(valid_observations_data["vcd"]), abs=_ABS_ERR_TOL
    )
    assert features[0][ExpFeaturesEnum.VCD_MAX_INDEX.value] == pytest.approx(
        np.argmax(valid_observations_data["vcd"]), abs=_ABS_ERR_TOL
    )

    # LYSED
    assert features[0][ExpFeaturesEnum.LYSED_END.value] == pytest.approx(
        valid_observations_data["lysed"][-1], abs=_ABS_ERR_TOL
    )

    # FEED
    assert features[0][ExpFeaturesEnum.TOTAL_FEED_GLC.value] == pytest.approx(
        np.sum(valid_profiles_data["feed_glc"]), abs=_ABS_ERR_TOL
    )
    assert features[0][ExpFeaturesEnum.TOTAL_FEED_GLN.value] == pytest.approx(
        np.sum(valid_profiles_data["feed_gln"]), abs=_ABS_ERR_TOL
    )

    # GLC
    assert features[0][ExpFeaturesEnum.GLC_MIN.value] == pytest.approx(
        np.min(valid_observations_data["glc"]), abs=_ABS_ERR_TOL
    )
    assert features[0][ExpFeaturesEnum.GLC_MAX.value] == pytest.approx(
        np.max(valid_observations_data["glc"]), abs=_ABS_ERR_TOL
    )
    assert features[0][ExpFeaturesEnum.GLC_END.value] == pytest.approx(
        valid_observations_data["glc"][-1], abs=_ABS_ERR_TOL
    )

    # GLN
    assert features[0][ExpFeaturesEnum.GLN_MIN.value] == pytest.approx(
        np.min(valid_observations_data["gln"]), abs=_ABS_ERR_TOL
    )
    assert features[0][ExpFeaturesEnum.GLN_MAX.value] == pytest.approx(
        np.max(valid_observations_data["gln"]), abs=_ABS_ERR_TOL
    )
    assert features[0][ExpFeaturesEnum.GLN_END.value] == pytest.approx(
        valid_observations_data["gln"][-1], abs=_ABS_ERR_TOL
    )

    # AMM
    assert features[0][ExpFeaturesEnum.AMM_MAX.value] == pytest.approx(
        np.max(valid_observations_data["amm"]), abs=_ABS_ERR_TOL
    )
    assert features[0][ExpFeaturesEnum.AMM_MAX_INDEX.value] == pytest.approx(
        np.argmax(valid_observations_data["amm"]), abs=_ABS_ERR_TOL
    )

    # LAC
    assert features[0][ExpFeaturesEnum.LAC_END.value] == pytest.approx(
        valid_observations_data["lac"][-1], abs=_ABS_ERR_TOL
    )

    # SCALARS
    assert features[0][ExpFeaturesEnum.TEMP_START.value] == pytest.approx(
        valid_scalars_data["temperature_start"], abs=_ABS_ERR_TOL
    )
    assert features[0][ExpFeaturesEnum.TEMP_END.value] == pytest.approx(
        valid_scalars_data["temperature_end"], abs=_ABS_ERR_TOL
    )
    assert features[0][ExpFeaturesEnum.TEMP_SHIFT.value] == pytest.approx(
        valid_scalars_data["temperature_shift"], abs=_ABS_ERR_TOL
    )
    assert features[0][ExpFeaturesEnum.PH_START.value] == pytest.approx(
        valid_scalars_data["ph_start"], abs=_ABS_ERR_TOL
    )
    assert features[0][ExpFeaturesEnum.PH_END.value] == pytest.approx(
        valid_scalars_data["ph_end"], abs=_ABS_ERR_TOL
    )
    assert features[0][ExpFeaturesEnum.PH_SHIFT.value] == pytest.approx(
        valid_scalars_data["ph_shift"], abs=_ABS_ERR_TOL
    )
    assert features[0][ExpFeaturesEnum.STIR.value] == pytest.approx(
        valid_scalars_data["stir"], abs=_ABS_ERR_TOL
    )
    assert features[0][ExpFeaturesEnum.DO.value] == pytest.approx(
        valid_scalars_data["do"], abs=_ABS_ERR_TOL
    )
