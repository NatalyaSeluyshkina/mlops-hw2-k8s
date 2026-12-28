"""Open Inference Protocol messages. The OpenAPI schema is generated from these types."""

from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field

from app.model import CLASSES, INPUT_SIZE

MAX_BATCH = 1024
FP32_MAX = 3.4028234663852886e38


def encodable(value: str) -> str:
    """JSON allows lone surrogates, but they cannot be sent back as UTF-8."""
    value.encode()  # UnicodeEncodeError is a ValueError, so pydantic reports it as a bad field.
    return value


Parameters = dict[str, Any]
Fp32 = Annotated[float, Field(strict=True, ge=-FP32_MAX, le=FP32_MAX, allow_inf_nan=False)]
Int64 = Annotated[int, Field(strict=True, ge=-(2**63), le=2**63 - 1)]
Row = Annotated[list[Fp32], Field(min_length=INPUT_SIZE, max_length=INPUT_SIZE, fail_fast=True)]
Flat = Annotated[
    list[Fp32],
    Field(min_length=INPUT_SIZE, max_length=INPUT_SIZE * MAX_BATCH, fail_fast=True),
]
Nested = Annotated[list[Row], Field(min_length=1, max_length=MAX_BATCH, fail_fast=True)]


class RequestInput(BaseModel):
    name: Literal["input"]
    shape: tuple[Annotated[int, Field(strict=True, ge=1, le=MAX_BATCH)], Literal[INPUT_SIZE]] = (
        Field(description=f"[batch, {INPUT_SIZE}]")
    )
    datatype: Literal["FP32"]
    parameters: Parameters | None = None
    data: Annotated[Flat | Nested, Field(union_mode="left_to_right")] = Field(
        description="Row-major tensor data, flat or nested. "
        "The number of elements must match the shape."
    )


class EntityInput(BaseModel):
    """Ids of images in the feature store, as an alternative to sending the pixels."""

    name: Literal["entity_id"]
    shape: tuple[Annotated[int, Field(strict=True, ge=1, le=MAX_BATCH)]] = Field(
        description="[batch]"
    )
    datatype: Literal["INT64"]
    parameters: Parameters | None = None
    data: list[Int64] = Field(min_length=1, max_length=MAX_BATCH)


class RequestOutput(BaseModel):
    name: Literal["probabilities", "label"]
    parameters: Parameters | None = None


class InferenceRequest(BaseModel):
    id: Annotated[str, AfterValidator(encodable)] | None = None
    parameters: Parameters | None = None
    inputs: list[Annotated[RequestInput | EntityInput, Field(discriminator="name")]] = Field(
        min_length=1, max_length=1, description="Either `input` or `entity_id`."
    )
    outputs: list[RequestOutput] | None = Field(
        default=None, description="Outputs to return; all of them when omitted or empty."
    )


class ResponseOutput(BaseModel):
    name: str
    shape: list[int]
    datatype: str
    data: list[float] | list[int]


class InferenceResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_name: str
    model_version: str
    id: str | None = None
    outputs: list[ResponseOutput]


class TensorMetadata(BaseModel):
    name: str
    datatype: str
    shape: list[int] = Field(description="Variable-size dimensions are -1.")


class ModelMetadata(BaseModel):
    name: str
    versions: list[str]
    platform: str
    inputs: list[TensorMetadata]
    outputs: list[TensorMetadata]
    properties: dict[str, str]


class ServerMetadata(BaseModel):
    name: str
    version: str
    extensions: list[str]


class Health(BaseModel):
    live: bool


class ModelReady(BaseModel):
    name: str
    ready: bool


class Error(BaseModel):
    error: str


INPUTS = [TensorMetadata(name="input", datatype="FP32", shape=[-1, INPUT_SIZE])]
OUTPUTS = [
    TensorMetadata(name="probabilities", datatype="FP32", shape=[-1, CLASSES]),
    TensorMetadata(name="label", datatype="INT64", shape=[-1]),
]
EXAMPLE = {
    "id": "42",
    "inputs": [
        {
            "name": "input",
            "shape": [1, INPUT_SIZE],
            "datatype": "FP32",
            "data": [0.0] * INPUT_SIZE,
        }
    ],
}
