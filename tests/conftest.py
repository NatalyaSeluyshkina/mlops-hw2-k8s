import os
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

WEIGHTS = Path(__file__).resolve().parent.parent / "model" / "model.safetensors"
os.environ["MODEL_NAME"] = "mnist-mlp"
os.environ["MODEL_PATH"] = str(WEIGHTS)
os.environ.pop("DB_HOST", None)

from app import download_model
from app.main import app


def wait_ready(client: TestClient) -> None:
    deadline = time.monotonic() + 10
    while client.get("/v2/health/ready").status_code != 200:
        assert time.monotonic() < deadline, "the model was not loaded in time"
        time.sleep(0.02)


@pytest.fixture(scope="session")
def client():
    download_model.main()  # does nothing when the weights are already there
    # raise_server_exceptions=False: an unhandled error must show up as a 500, as it would live.
    with TestClient(app, raise_server_exceptions=False) as test_client:
        wait_ready(test_client)
        yield test_client


@pytest.fixture
def make_request():
    def build(batch: int = 1, **input_overrides) -> dict:
        tensor = {
            "name": "input",
            "shape": [batch, 784],
            "datatype": "FP32",
            "data": [0.0] * (784 * batch),
        }
        return {"inputs": [tensor | input_overrides]}

    return build
