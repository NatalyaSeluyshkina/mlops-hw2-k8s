"""Fuzzers read the published schema, so it has to describe the input exactly."""


def test_input_signature_is_exact(client):
    schemas = client.get("/openapi.json").json()["components"]["schemas"]
    tensor = schemas["RequestInput"]
    assert set(tensor["required"]) == {"name", "shape", "datatype", "data"}
    assert tensor["properties"]["name"]["const"] == "input"
    assert tensor["properties"]["datatype"]["const"] == "FP32"
    batch, features = tensor["properties"]["shape"]["prefixItems"]
    assert (batch["minimum"], batch["maximum"]) == (1, 1024)
    assert features["const"] == 784


def test_errors_are_documented_as_oip_errors(client):
    paths = client.get("/openapi.json").json()["paths"]
    for path, operations in paths.items():
        for operation in operations.values():
            assert "422" not in operation["responses"], path
    infer = paths["/v2/models/{model_name}/infer"]["post"]["responses"]
    assert {"200", "400", "404", "413", "415"} <= set(infer)


def test_documented_example_works(client):
    schema = client.get("/openapi.json").json()
    content = schema["paths"]["/v2/models/{model_name}/infer"]["post"]["requestBody"]["content"]
    (example,) = content["application/json"]["examples"].values()
    response = client.post("/v2/models/mnist-mlp/infer", json=example["value"])
    assert response.status_code == 200


def test_path_parameters_name_the_model(client):
    """With a free-form string here, schema-based fuzzers only ever reach the 404 branch."""
    for path, operations in client.get("/openapi.json").json()["paths"].items():
        for operation in operations.values():
            values = {p["name"]: p["schema"]["const"] for p in operation.get("parameters", [])}
            expected = {"model_name": "mnist-mlp", "model_version": "1"}
            assert values == {name: expected[name] for name in expected if f"{{{name}}}" in path}
