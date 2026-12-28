"""Put the pinned model weights at MODEL_PATH. Runs as the model-download Job."""

import hashlib
import os
import sys
import urllib.request
from pathlib import Path

REVISION = "7ed1e96d182395fd7380ea8495b9eb2364ce9dc1"
SHA256 = "59dfd2968fc0c60192c8e41ecff29f9271ec625684c9c3368ceae4166d089aec"
URL = f"https://huggingface.co/dacorvo/mnist-mlp/resolve/{REVISION}/model.safetensors"


def main() -> None:
    target = Path(os.environ["MODEL_PATH"])
    if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == SHA256:
        print(f"{target} is already in place, nothing to download")
        return

    with urllib.request.urlopen(URL, timeout=60) as response:
        payload = response.read()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != SHA256:
        sys.exit(f"checksum mismatch: expected {SHA256}, got {digest}")

    # Replicas poll this path, so the file has to appear there complete.
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".partial")
    partial.write_bytes(payload)
    partial.replace(target)
    print(f"saved {target} ({len(payload)} bytes)")


if __name__ == "__main__":
    main()
