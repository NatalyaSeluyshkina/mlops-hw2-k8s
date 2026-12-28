"""REST server for the Open Inference Protocol (v2)."""

import asyncio
import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from fastapi import Body, Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.responses import Response
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app import schemas
from app.features import FeatureStore, FeatureStoreUnavailable, UnknownEntity
from app.model import INPUT_SIZE, MnistMlp

SERVER_NAME = "mnist-oip"
SERVER_VERSION = os.environ.get("APP_VERSION", "dev")  # baked into the image at build time
MODEL_NAME = os.environ["MODEL_NAME"]
MODEL_PATH = Path(os.environ["MODEL_PATH"])
MODEL_VERSION = "1"
MAX_BODY_BYTES = 32 * 2**20
LOAD_RETRY_SECONDS = 1

logger = logging.getLogger("uvicorn.error")


def error_response(status: int, message: str, headers: dict | None = None) -> Response:
    # json.dumps escapes non-ASCII, so echoing odd client input can never break the encoding.
    body = json.dumps({"error": message[:1000]})
    return Response(body, status, headers, media_type="application/json")


class BodyLimit:
    """Reject bodies over the limit, whether or not Content-Length is honest."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        message = f"request body exceeds {MAX_BODY_BYTES} bytes"
        declared = dict(scope["headers"]).get(b"content-length", b"0")
        if declared.isdigit() and int(declared) > MAX_BODY_BYTES:
            await error_response(413, message)(scope, receive, send)
            return

        received = 0

        async def limited_receive() -> Message:
            nonlocal received
            chunk = await receive()
            received += len(chunk.get("body", b""))
            if received > MAX_BODY_BYTES:
                raise HTTPException(413, message)
            return chunk

        await self.app(scope, limited_receive, send)


async def load_model(app: FastAPI) -> None:
    """Keep trying until the model is there: the download Job may finish after this replica starts."""
    last_error = None
    while True:
        try:
            app.state.model = await asyncio.to_thread(MnistMlp, MODEL_PATH)
        except Exception as error:  # noqa: BLE001 - whatever is wrong, the replica is not ready
            if str(error) != last_error:
                last_error = str(error)
                logger.warning("cannot load %s yet: %s", MODEL_PATH, last_error)
            await asyncio.sleep(LOAD_RETRY_SECONDS)
        else:
            logger.info("loaded %s from %s", MODEL_NAME, MODEL_PATH)
            return


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = None
    app.state.features = await FeatureStore.from_env()
    loading = asyncio.create_task(load_model(app))
    yield
    loading.cancel()
    if app.state.features:
        await app.state.features.close()


app = FastAPI(
    title=SERVER_NAME,
    version=SERVER_VERSION,
    description="MNIST digit classifier (dacorvo/mnist-mlp) behind the Open Inference Protocol.",
    lifespan=lifespan,
)
app.add_middleware(BodyLimit)


@app.exception_handler(StarletteHTTPException)
async def on_http_error(request: Request, exc: StarletteHTTPException) -> Response:
    return error_response(exc.status_code, str(exc.detail), exc.headers)


@app.exception_handler(RequestValidationError)
async def on_validation_error(request: Request, exc: RequestValidationError) -> Response:
    details = (
        f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}"
        for error in exc.errors()[:5]
    )
    in_path = any(error["loc"][0] == "path" for error in exc.errors())
    return error_response(404 if in_path else 400, "; ".join(details))


@app.exception_handler(Exception)
async def on_unexpected_error(request: Request, exc: Exception) -> Response:
    return error_response(500, "internal server error")


def errors(*statuses: int) -> dict:
    # An explicit 4XX entry also stops FastAPI from documenting its default 422 response.
    return {status: {"model": schemas.Error} for status in (*statuses, "4XX")}


def known_model(model_name: Literal[MODEL_NAME]) -> None:
    """Publish the only valid model name in the OpenAPI schema; others end up as a 404."""


def known_version(model_version: Literal[MODEL_VERSION]) -> None:
    """Same for the version."""


def loaded_model(request: Request) -> MnistMlp:
    if request.app.state.model is None:
        raise HTTPException(503, "the model is not loaded yet")
    return request.app.state.model


def json_content(request: Request) -> None:
    content_type = request.headers.get("content-type", "application/json")
    if content_type.partition(";")[0].strip().lower() != "application/json":
        raise HTTPException(415, "content type must be application/json")


@app.get("/v2/health/live", tags=["health"])
async def server_live() -> schemas.Health:
    return schemas.Health(live=True)


@app.get("/v2/health/ready", tags=["health"], responses=errors(503))
async def server_ready(request: Request) -> schemas.Health:
    loaded_model(request)
    return schemas.Health(live=True)


@app.get("/v2", tags=["metadata"])
@app.get("/v2/", tags=["metadata"], include_in_schema=False)
async def server_metadata() -> schemas.ServerMetadata:
    return schemas.ServerMetadata(name=SERVER_NAME, version=SERVER_VERSION, extensions=[])


MODEL_ROUTE = "/v2/models/{model_name}"
VERSION_ROUTE = MODEL_ROUTE + "/versions/{model_version}"
MODEL = [Depends(known_model)]
VERSION = [Depends(known_model), Depends(known_version)]


@app.get(VERSION_ROUTE, tags=["metadata"], responses=errors(404), dependencies=VERSION)
@app.get(MODEL_ROUTE, tags=["metadata"], responses=errors(404), dependencies=MODEL)
async def model_metadata() -> schemas.ModelMetadata:
    return schemas.ModelMetadata(
        name=MODEL_NAME,
        versions=[MODEL_VERSION],
        platform="numpy_safetensors",
        # Only the pixels: entity_id is an alternative to them, and clients that fill in every
        # listed input would otherwise send both.
        inputs=schemas.INPUTS,
        outputs=schemas.OUTPUTS,
        properties={
            "max_batch_size": str(schemas.MAX_BATCH),
            "service_version": SERVER_VERSION,
            "source": "https://huggingface.co/dacorvo/mnist-mlp",
        },
    )


@app.get(VERSION_ROUTE + "/ready", tags=["health"], responses=errors(404), dependencies=VERSION)
@app.get(MODEL_ROUTE + "/ready", tags=["health"], responses=errors(404), dependencies=MODEL)
async def model_ready(request: Request) -> schemas.ModelReady:
    return schemas.ModelReady(name=MODEL_NAME, ready=request.app.state.model is not None)


def check_size(size: int, shape: tuple[int, ...], expected: int) -> None:
    if size != expected:
        raise HTTPException(
            400, f"data has {size} elements, but shape {list(shape)} needs {expected}"
        )


def sent_images(tensor: schemas.RequestInput) -> np.ndarray:
    data = np.asarray(tensor.data, dtype=np.float64)
    batch = tensor.shape[0]
    check_size(data.size, tensor.shape, batch * INPUT_SIZE)
    return data.reshape(batch, INPUT_SIZE)


async def stored_images(store: FeatureStore | None, tensor: schemas.EntityInput) -> np.ndarray:
    check_size(len(tensor.data), tensor.shape, tensor.shape[0])
    if store is None:
        raise HTTPException(503, "the feature store is not configured")
    try:
        return await store.images(tensor.data)
    except UnknownEntity as error:
        raise HTTPException(404, str(error)) from error
    except FeatureStoreUnavailable as error:
        logger.warning("feature store: %s", error)
        raise HTTPException(503, "the feature store is unavailable") from error


INFER_OPTIONS = {
    "tags": ["inference"],
    "responses": errors(400, 404, 413, 415, 503),
    "response_model_exclude_none": True,
}


@app.post(VERSION_ROUTE + "/infer", dependencies=[*VERSION, Depends(json_content)], **INFER_OPTIONS)
@app.post(MODEL_ROUTE + "/infer", dependencies=[*MODEL, Depends(json_content)], **INFER_OPTIONS)
async def infer(
    request: Request,
    payload: Annotated[
        schemas.InferenceRequest,
        Body(openapi_examples={"blank image": {"value": schemas.EXAMPLE}}),
    ],
) -> schemas.InferenceResponse:
    model = loaded_model(request)
    tensor = payload.inputs[0]
    batch = tensor.shape[0]
    if isinstance(tensor, schemas.EntityInput):
        images = await stored_images(request.app.state.features, tensor)
    else:
        images = sent_images(tensor)

    probabilities = model.predict(images)
    outputs = [
        schemas.ResponseOutput(
            name="probabilities",
            shape=list(probabilities.shape),
            datatype="FP32",
            data=probabilities.astype(np.float32).ravel().tolist(),
        ),
        schemas.ResponseOutput(
            name="label",
            shape=[batch],
            datatype="INT64",
            data=probabilities.argmax(axis=1).tolist(),
        ),
    ]
    if payload.outputs:
        requested = {output.name for output in payload.outputs}
        outputs = [output for output in outputs if output.name in requested]
    return schemas.InferenceResponse(
        model_name=MODEL_NAME, model_version=MODEL_VERSION, id=payload.id, outputs=outputs
    )
