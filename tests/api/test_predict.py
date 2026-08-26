import math
from copy import deepcopy
from unittest.mock import Mock, patch

import pytest
from httpx import AsyncClient

# --- Happy path ---


@pytest.mark.asyncio
async def test_predict_valid_request(client: AsyncClient, valid_predict_payload: dict):
    response = await client.post("/predict", json=valid_predict_payload)
    assert response.status_code == 200

    body = response.json()

    # check datatypes
    assert isinstance(body["id"], str)
    assert isinstance(body["output_time_step_in_days"], int)
    assert isinstance(body["titer_predicted_val"], float)

    # check values
    assert body["output_time_step_in_days"] == valid_predict_payload["timestamps"][-1]
    assert math.isfinite(body["titer_predicted_val"])


# --- 400 Bad Request: validation errors ---


@pytest.mark.asyncio
async def test_predict_invalid_request(client: AsyncClient):
    """Sending malformed JSON triggers a parse error → 400."""
    response = await client.post(
        "/predict",
        content=b"not valid json",
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 400


@pytest.mark.asyncio
async def test_predict_missing_top_level_field(client: AsyncClient, valid_predict_payload: dict):
    """Omitting 'timestamps' triggers FastAPI's RequestValidationError → 400."""
    payload = deepcopy(valid_predict_payload)
    del payload["timestamps"]

    response = await client.post("/predict", json=payload)
    assert response.status_code == 400
    assert "detail" in response.json()


@pytest.mark.asyncio
@pytest.mark.parametrize("drop_key", ["Z:FeedStart", "Z:tempStart", "Z:DO"])
async def test_predict_missing_required_value_key(
    client: AsyncClient, valid_predict_payload: dict, drop_key: str
):
    """Dropping a required key from 'values' triggers the check_required_keys validator → 400."""
    payload = deepcopy(valid_predict_payload)
    del payload["values"][drop_key]

    response = await client.post("/predict", json=payload)
    assert response.status_code == 400


@pytest.mark.asyncio
async def test_predict_value_length_mismatch(client: AsyncClient, valid_predict_payload: dict):
    """A W:* array with wrong length triggers the check_key_values_lengths validator → 400."""
    payload = deepcopy(valid_predict_payload)
    payload["values"]["W:temp"] = [36.0, 37.0]  # should be length 15

    response = await client.post("/predict", json=payload)
    assert response.status_code == 400


# --- 500 Internal Server Error ---


@pytest.mark.asyncio
async def test_predict_model_not_loaded(client: AsyncClient, valid_predict_payload: dict):
    """When ml_models is empty (model not loaded), the endpoint returns 500."""
    with patch("dhcc_api.app.ml_models", {}):
        response = await client.post("/predict", json=valid_predict_payload)

    assert response.status_code == 500
    assert "model not loaded" in response.json()["detail"].lower()


@pytest.mark.asyncio
async def test_predict_internal_error(client: AsyncClient, valid_predict_payload: dict):
    """When the predictor raises an unexpected exception, the endpoint returns 500."""
    mock_predictor = Mock()
    mock_predictor.predict.side_effect = Exception("boom")

    with patch("dhcc_api.app.ml_models", {"predictor": mock_predictor}):
        response = await client.post("/predict", json=valid_predict_payload)

    assert response.status_code == 500
