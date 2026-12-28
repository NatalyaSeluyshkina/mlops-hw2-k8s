"""Behaviour the Kubernetes manifests rely on."""

import os
import shutil
import subprocess
import sys

import numpy as np
import pytest
from conftest import WEIGHTS, wait_ready
from fastapi.testclient import TestClient

from app import download_model, main
from app.features import FeatureStoreUnavailable, UnknownEntity

INFER = "/v2/models/mnist-mlp/infer"


def by_entity(*ids, **overrides):
    tensor = {"name": "entity_id", "shape": [len(ids)], "datatype": "INT64", "data": list(ids)}
    return {"inputs": [tensor | overrides]}


def test_replica_waits_for_the_model(client, make_request, tmp_path, monkeypatch):
    path = tmp_path / "model.safetensors"
    monkeypatch.setattr(main, "MODEL_PATH", path)
    monkeypatch.setattr(main, "LOAD_RETRY_SECONDS", 0.01)
    with TestClient(main.app) as waiting:
        assert waiting.get("/v2/health/live").status_code == 200
        assert waiting.get("/v2/health/ready").status_code == 503
        assert waiting.get("/v2/models/mnist-mlp/ready").json()["ready"] is False
        assert waiting.post(INFER, json=make_request()).status_code == 503
        shutil.copy(WEIGHTS, path)
        wait_ready(waiting)
        assert waiting.post(INFER, json=make_request()).status_code == 200


def test_model_name_comes_from_the_environment():
    code = (
        "from fastapi.testclient import TestClient\n"
        "from app.main import app\n"
        "with TestClient(app) as c:\n"
        "    print(c.get('/v2/models/renamed').json()['name'])\n"
        "    print(c.get('/v2/models/mnist-mlp').status_code)\n"
        "    print(c.get('/v2').json()['version'])\n"
    )
    env = os.environ | {"MODEL_NAME": "renamed", "APP_VERSION": "9.9.9"}
    result = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False
    )
    assert result.stdout.split() == ["renamed", "404", "9.9.9"], result.stderr


def test_download_is_skipped_when_the_file_is_in_place(client, monkeypatch, capsys):
    def no_network(*args, **kwargs):
        raise AssertionError("must not download again")

    monkeypatch.setattr(download_model.urllib.request, "urlopen", no_network)
    download_model.main()
    assert "already in place" in capsys.readouterr().out


class FakeStore:
    def __init__(self, images=None, error=None):
        self._images, self._error = images or {}, error

    async def images(self, entity_ids):
        if self._error:
            raise self._error
        return np.stack([self._images[entity_id] for entity_id in entity_ids])


@pytest.fixture
def use_store(client):
    yield lambda store: setattr(client.app.state, "features", store)
    client.app.state.features = None


def test_prediction_by_entity_id(client, make_request, use_store):
    rows = {1: [0.5] * 784, 2: [-0.25] * 784}
    use_store(FakeStore({key: np.array(row) for key, row in rows.items()}))
    stored = client.post(INFER, json=by_entity(2, 1))
    sent = client.post(INFER, json=make_request(2, data=[rows[2], rows[1]]))
    assert stored.status_code == 200
    assert stored.json() == sent.json()
    names = [tensor["name"] for tensor in client.get("/v2/models/mnist-mlp").json()["inputs"]]
    assert names == ["input"]  # clients that fill in every listed input must send one tensor


@pytest.mark.parametrize(
    ("error", "status"), [(UnknownEntity("no 7"), 404), (FeatureStoreUnavailable("down"), 503)]
)
def test_feature_store_errors(client, use_store, error, status):
    use_store(FakeStore(error=error))
    assert client.post(INFER, json=by_entity(7)).status_code == status


def test_entity_id_without_a_feature_store(client):
    assert client.post(INFER, json=by_entity(1)).status_code == 503


@pytest.mark.parametrize(
    "overrides",
    [{"shape": [2]}, {"data": []}, {"data": ["1"]}, {"data": [2**63]}, {"datatype": "FP32"}],
)
def test_invalid_entity_tensor(client, overrides):
    assert client.post(INFER, json=by_entity(1, **overrides)).status_code == 400


def test_stored_values_may_be_bytes_or_hex():
    from app.features import decode

    raw = bytes(range(256)) * 3 + bytes(16)
    assert decode(raw) == raw
    assert decode(raw.hex().encode()) == raw
    for broken in (b"zz" * 784, b"00" * 783, b""):
        with pytest.raises(ValueError):
            decode(broken)
