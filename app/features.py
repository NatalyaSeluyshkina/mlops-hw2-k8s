"""Feature store: 28x28 MNIST images kept in Redis under image:<entity_id>.

A value is the 784 raw pixels (0-255), either as bytes or as a hex string, so that
redis-cli can set it from a shell.
"""

import os

import numpy as np
import redis.asyncio as redis
from redis.exceptions import RedisError

from app.model import INPUT_SIZE

KEY = "image:{}"


class FeatureStoreUnavailable(Exception):
    pass


class UnknownEntity(Exception):
    pass


def decode(value: bytes) -> bytes:
    if len(value) == INPUT_SIZE:
        return value
    try:
        pixels = bytes.fromhex(value.decode("ascii"))
    except (UnicodeDecodeError, ValueError):
        pixels = b""
    if len(pixels) != INPUT_SIZE:
        raise ValueError(f"expected {INPUT_SIZE} pixels")
    return pixels


class FeatureStore:
    def __init__(self, client: redis.Redis) -> None:
        self._client = client

    @classmethod
    async def from_env(cls) -> "FeatureStore | None":
        """Return None when no database is configured; pixel requests work without one."""
        if not os.environ.get("DB_HOST"):
            return None
        client = redis.Redis(
            host=os.environ["DB_HOST"],
            port=int(os.environ.get("DB_PORT", "6379")),
            username=os.environ.get("DB_USER") or None,
            password=os.environ.get("DB_PASSWORD") or None,
            socket_connect_timeout=3,
            socket_timeout=3,
        )  # connects on the first request: the database must not block the startup
        return cls(client)

    async def close(self) -> None:
        await self._client.aclose()

    async def images(self, entity_ids: list[int]) -> np.ndarray:
        """Return normalised images [len(entity_ids), 784] in the order of the ids."""
        try:
            values = await self._client.mget([KEY.format(entity_id) for entity_id in entity_ids])
        except (RedisError, OSError) as error:
            raise FeatureStoreUnavailable(type(error).__name__) from error
        pixels = []
        for entity_id, value in zip(entity_ids, values, strict=True):
            if value is None:
                raise UnknownEntity(f"no features for entity_id {entity_id}")
            try:
                pixels.append(decode(value))
            except ValueError as error:
                raise FeatureStoreUnavailable(f"image:{entity_id}: {error}") from error
        images = np.frombuffer(b"".join(pixels), np.uint8).reshape(-1, INPUT_SIZE)
        return (images / 255 - 0.1307) / 0.3081  # the normalisation from the model card
