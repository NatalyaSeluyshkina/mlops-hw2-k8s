"""The happy path of every Open Inference Protocol endpoint."""

import pytest

MODEL = "/v2/models/mnist-mlp"
PREFIXES = [MODEL, f"{MODEL}/versions/1"]


def test_liveness(client):
    response = client.get("/v2/health/live")
    assert (response.status_code, response.json()) == (200, {"live": True})


def test_readiness(client):
    response = client.get("/v2/health/ready")
    assert (response.status_code, response.json()) == (200, {"live": True})


@pytest.mark.parametrize("path", ["/v2", "/v2/"])
def test_server_metadata(client, path):
    response = client.get(path, follow_redirects=False)
    assert response.status_code == 200
    assert response.json() == {"name": "mnist-oip", "version": "dev", "extensions": []}


@pytest.mark.parametrize("prefix", PREFIXES)
def test_model_ready(client, prefix):
    response = client.get(f"{prefix}/ready")
    assert (response.status_code, response.json()) == (200, {"name": "mnist-mlp", "ready": True})


@pytest.mark.parametrize("prefix", PREFIXES)
def test_model_metadata(client, prefix):
    response = client.get(prefix)
    assert response.status_code == 200
    body = response.json()
    assert body["name"] == "mnist-mlp"
    assert body["versions"] == ["1"]
    assert body["platform"]
    assert body["inputs"] == [{"name": "input", "datatype": "FP32", "shape": [-1, 784]}]
    assert body["outputs"] == [
        {"name": "probabilities", "datatype": "FP32", "shape": [-1, 10]},
        {"name": "label", "datatype": "INT64", "shape": [-1]},
    ]
    assert all(isinstance(value, str) for value in body["properties"].values())


@pytest.mark.parametrize("prefix", PREFIXES)
@pytest.mark.parametrize("batch", [1, 3])
def test_infer(client, make_request, prefix, batch):
    response = client.post(f"{prefix}/infer", json=make_request(batch) | {"id": "42"})
    assert response.status_code == 200
    body = response.json()
    assert (body["model_name"], body["model_version"], body["id"]) == ("mnist-mlp", "1", "42")
    probabilities, label = body["outputs"]
    assert (probabilities["name"], probabilities["datatype"]) == ("probabilities", "FP32")
    assert probabilities["shape"] == [batch, 10]
    assert len(probabilities["data"]) == batch * 10
    assert sum(probabilities["data"][:10]) == pytest.approx(1, abs=1e-5)
    assert (label["name"], label["datatype"], label["shape"]) == ("label", "INT64", [batch])
    first = probabilities["data"][:10]
    assert label["data"][0] == first.index(max(first))


def test_id_is_omitted_when_not_given(client, make_request):
    assert "id" not in client.post(f"{MODEL}/infer", json=make_request()).json()


def test_nested_and_flat_data_are_equivalent(client, make_request):
    rows = [[0.5] * 784, [-0.25] * 784]
    nested = client.post(f"{MODEL}/infer", json=make_request(2, data=rows))
    flat = client.post(f"{MODEL}/infer", json=make_request(2, data=rows[0] + rows[1]))
    assert nested.status_code == 200
    assert nested.json() == flat.json()


def test_integers_are_valid_fp32(client, make_request):
    assert client.post(f"{MODEL}/infer", json=make_request(data=[1] * 784)).status_code == 200


def test_requested_outputs_are_selected(client, make_request):
    payload = make_request() | {"outputs": [{"name": "label"}]}
    outputs = client.post(f"{MODEL}/infer", json=payload).json()["outputs"]
    assert [output["name"] for output in outputs] == ["label"]


def test_null_optional_fields_are_accepted(client, make_request):
    """Several OIP clients serialise unset optional fields as null."""
    payload = make_request(parameters=None) | {"id": None, "parameters": None, "outputs": None}
    assert client.post(f"{MODEL}/infer", json=payload).status_code == 200


@pytest.mark.parametrize("value", [3.4028234e38, -3.4028234e38, 1e-45])
def test_extreme_fp32_values_do_not_overflow(client, make_request, value):
    response = client.post(f"{MODEL}/infer", json=make_request(data=[value, -value] * 392))
    assert response.status_code == 200
    assert sum(response.json()["outputs"][0]["data"]) == pytest.approx(1, abs=1e-5)
