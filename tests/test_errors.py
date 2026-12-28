"""Anything malformed gets a 4xx with the OIP error object, never a 5xx."""

import json

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

INFER = "/v2/models/mnist-mlp/infer"
JSON = {"content-type": "application/json"}


def assert_error(response, status):
    assert response.status_code == status, response.text[:300]
    body = response.json()
    assert list(body) == ["error"]
    assert isinstance(body["error"], str) and 0 < len(body["error"]) < 2000


@pytest.mark.parametrize(
    "overrides",
    [
        {"name": "other"},
        {"datatype": "INT32"},
        {"datatype": "fp32"},
        {"shape": [2, 784]},
        {"shape": [784]},
        {"shape": [1, 1, 784]},
        {"shape": [1, 783], "data": [0.0] * 783},
        {"shape": [0, 784], "data": []},
        {"shape": [-1, 784]},
        {"shape": [2**64, 784]},
        {"shape": []},
        {"shape": ["1", 784]},
        {"shape": None},
        {"data": []},
        {"data": None},
        {"data": "0" * 784},
        {"data": [0.0] * 783},
        {"data": [[0.0] * 783]},
        {"data": [[0.0] * 784, 0.0]},
        {"data": [[[0.0] * 784]]},
        {"data": [True] * 784},
        {"data": ["1"] * 784},
        {"data": [None] * 784},
        {"data": [1e39] * 784},
        {"data": [10**400] * 784},
        {"data": [{}] * 784},
    ],
    ids=lambda overrides: str(overrides)[:50],
)
def test_invalid_tensor(client, make_request, overrides):
    assert_error(client.post(INFER, json=make_request(**overrides)), 400)


@pytest.mark.parametrize("field", ["name", "shape", "datatype", "data"])
def test_missing_tensor_field(client, make_request, field):
    payload = make_request()
    del payload["inputs"][0][field]
    assert_error(client.post(INFER, json=payload), 400)


@pytest.mark.parametrize(
    "change",
    [
        {"inputs": []},
        {"inputs": None},
        {"inputs": {}},
        {"id": 42},
        {"parameters": []},
        {"outputs": [{"name": "unknown"}]},
        {"outputs": [{}]},
        {"outputs": "label"},
    ],
    ids=str,
)
def test_invalid_envelope(client, make_request, change):
    assert_error(client.post(INFER, json=make_request() | change), 400)


def test_duplicate_input(client, make_request):
    payload = make_request()
    assert_error(client.post(INFER, json={"inputs": payload["inputs"] * 2}), 400)


@pytest.mark.parametrize(
    "body",
    [
        b"",
        b"{",
        b"null",
        b"[]",
        b"1",
        b'"text"',
        b"\xff\xfe\x00",
        b"[" * 200_000,
        b'{"inputs": ' + b"[" * 200_000 + b"]" * 200_000 + b"}",
        b'{"inputs": ' + b"9" * 5000 + b"}",
        b'{"id": "\\ud800", "inputs": []}',
    ],
    ids=lambda body: str(body[:30]),
)
def test_malformed_body(client, body):
    assert_error(client.post(INFER, content=body, headers=JSON), 400)


@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity"])
def test_non_finite_numbers(client, make_request, literal):
    body = json.dumps(make_request()).replace("0.0", literal, 1)
    assert_error(client.post(INFER, content=body, headers=JSON), 400)


def test_lone_surrogate_in_id(client, make_request):
    body = json.dumps(make_request() | {"id": "\ud800"})
    assert_error(client.post(INFER, content=body, headers=JSON), 400)


def test_batch_limit(client, make_request):
    assert client.post(INFER, json=make_request(1024)).status_code == 200
    assert_error(client.post(INFER, json=make_request(1025)), 400)


def test_body_size_limit(client):
    assert_error(client.post(INFER, content=b" " * (32 * 2**20 + 1), headers=JSON), 413)


def test_body_size_limit_without_content_length(client):
    chunks = (b" " * 2**20 for _ in range(33))
    assert_error(client.post(INFER, content=chunks, headers=JSON), 413)


def test_unsupported_content_type(client, make_request):
    body = json.dumps(make_request())
    assert_error(client.post(INFER, content=body, headers={"content-type": "text/plain"}), 415)


@pytest.mark.parametrize(
    "path",
    [
        "/",
        "/v1/models",
        "/v2/models/unknown",
        "/v2/models/unknown/ready",
        "/v2/models/mnist-mlp/versions/2",
        "/v2/models/mnist-mlp/versions/2/ready",
        "/v2/models/%00%ff",
    ],
)
def test_unknown_resource(client, path):
    assert_error(client.get(path), 404)


@pytest.mark.parametrize("path", ["unknown", "mnist-mlp/versions/2"])
def test_infer_unknown_model(client, make_request, path):
    assert_error(client.post(f"/v2/models/{path}/infer", json=make_request()), 404)


def test_wrong_method(client):
    assert_error(client.get(INFER), 405)


json_values = st.recursive(
    st.none() | st.booleans() | st.integers() | st.floats() | st.text(max_size=20),
    lambda child: (
        st.lists(child, max_size=5) | st.dictionaries(st.text(max_size=10), child, max_size=5)
    ),
    max_leaves=20,
)
fields = st.sampled_from(["name", "shape", "datatype", "data", "parameters"])


@settings(
    max_examples=300, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
@given(mutations=st.dictionaries(fields, json_values), envelope=json_values)
def test_random_mutations_never_crash(client, make_request, mutations, envelope):
    for payload in (make_request(**mutations), {"inputs": envelope}, envelope):
        response = client.post(INFER, content=json.dumps(payload), headers=JSON)
        assert response.status_code in (200, 400), response.text[:300]
