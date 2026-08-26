import asyncio
import json
from contextlib import asynccontextmanager

import pydantic
from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from dhcc.inference import BasePredictor, TiterFeatureExtractor, TiterPredictor
from dhcc_api import CONFIG_DIR, APIMapper, PredictRequest, PredictResponse

ml_models: dict[str, BasePredictor] = {}


def _load_config():
    with open(CONFIG_DIR / "config.json") as f:
        return json.load(f)


@asynccontextmanager
async def lifespan(app: FastAPI):
    config = await asyncio.to_thread(_load_config)

    ml_models["predictor"] = TiterPredictor(
        model_file_name=config["titer_predictor_model_name"],
        feature_extractor=TiterFeatureExtractor(),
    )

    yield

    ml_models.clear()


app = FastAPI(lifespan=lifespan)


@app.get("/health", operation_id="getHealth")
async def health_check():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse, operation_id="postPredict")
async def predict(request: PredictRequest):
    predictor = await _get_predictor_model()
    response = await _run_predictor_model(predictor=predictor, request=request)
    return response


@app.exception_handler(RequestValidationError)
async def request_validation_exception_handler(request, exc):
    return JSONResponse(status_code=400, content={"detail": str(exc)})


async def _get_predictor_model() -> BasePredictor:
    predictor: BasePredictor = ml_models.get("predictor")
    if predictor is None:
        raise HTTPException(status_code=500, detail="Prediction model not loaded")
    return predictor


async def _run_predictor_model(
    predictor: BasePredictor, request: PredictRequest
) -> PredictResponse:

    # Run predictor with input experiment
    try:
        input_data = APIMapper.map_to_experiment_input(request)
        output_data = await asyncio.to_thread(predictor.predict, input_data=input_data)

    except pydantic.ValidationError as e:
        raise HTTPException(status_code=400, detail=str(e))

    except Exception:  # noqa: BLE001
        raise HTTPException(status_code=500, detail="Internal server error")

    # Map output data to response schema
    try:
        response = APIMapper.map_to_experiment_output(output_data)

    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Internal server error: {e!s}")

    return response
