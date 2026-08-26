from uuid import uuid1

from dhcc.models import (
    ExperimentInput,
    ExperimentInputObservations,
    ExperimentInputProfiles,
    ExperimentInputScalars,
    ExperimentOutput,
)
from dhcc_api.predict_request import PredictRequest
from dhcc_api.predict_response import PredictResponse


class APIMapper:
    @staticmethod
    def map_to_experiment_input(request: PredictRequest) -> ExperimentInput:
        return ExperimentInput(
            id=str(uuid1()),  # FIXME: No experimentId provided in request --> generate random Id
            scalars=_map_to_input_scalars(request),
            profiles=_map_to_input_profiles(request),
            observations=_map_to_input_observations(request),
        )

    @staticmethod
    def map_to_experiment_output(output: ExperimentOutput) -> PredictResponse:
        return PredictResponse(
            id=output.id,
            output_time_step_in_days=output.output_time_step_in_days,
            titer_predicted_val=output.titer_val,
        )


def _map_to_input_scalars(request: PredictRequest) -> ExperimentInputScalars:
    return ExperimentInputScalars(
        feed_start=int(request.values["Z:FeedStart"][0]),
        feed_end=int(request.values["Z:FeedEnd"][0]),
        feed_rate_glc=float(request.values["Z:FeedRateGlc"][0]),
        feed_rate_gln=float(request.values["Z:FeedRateGln"][0]),
        ph_start=float(request.values["Z:phStart"][0]),
        ph_end=float(request.values["Z:phEnd"][0]),
        ph_shift=int(request.values["Z:phShift"][0]),
        temperature_start=float(request.values["Z:tempStart"][0]),
        temperature_end=float(request.values["Z:tempEnd"][0]),
        temperature_shift=int(request.values["Z:tempShift"][0]),
        stir=float(request.values["Z:Stir"][0]),
        do=float(request.values["Z:DO"][0]),
        exp_duration=int(request.values["Z:ExpDuration"][0]),
    )


def _map_to_input_profiles(request: PredictRequest) -> ExperimentInputProfiles:
    return ExperimentInputProfiles(
        num_time_steps_in_days=len(request.timestamps) - 1,
        temperature=request.values["W:temp"],
        ph=request.values["W:pH"],
        feed_glc=request.values["W:FeedGlc"],
        feed_gln=request.values["W:FeedGln"],
    )


def _map_to_input_observations(request: PredictRequest) -> ExperimentInputObservations:
    return ExperimentInputObservations(
        num_time_steps_in_days=len(request.timestamps) - 1,
        vcd=request.values["X:VCD"],
        glc=request.values["X:Glc"],
        gln=request.values["X:Gln"],
        amm=request.values["X:Amm"],
        lac=request.values["X:Lac"],
        lysed=request.values["X:Lysed"],
    )
