"""Measure accuracy on the 10 000 MNIST test images through the running service.

Fails below 95%: the published weights score 96.6%.

Usage: python scripts/evaluate.py [http://localhost:8080]
"""

import gzip
import json
import sys
import urllib.request

import numpy as np

MNIST = "https://storage.googleapis.com/cvdf-datasets/mnist/"
BATCH = 500


def download(name: str, header: int) -> np.ndarray:
    with urllib.request.urlopen(MNIST + name, timeout=60) as response:
        return np.frombuffer(gzip.decompress(response.read()), np.uint8, offset=header)


def classify(base_url: str, images: np.ndarray) -> list[int]:
    payload = {
        "inputs": [
            {
                "name": "input",
                "shape": list(images.shape),
                "datatype": "FP32",
                "data": images.ravel().tolist(),
            }
        ],
        "outputs": [{"name": "label"}],
    }
    request = urllib.request.Request(
        f"{base_url}/v2/models/mnist-mlp/infer",
        json.dumps(payload).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)["outputs"][0]["data"]


def main() -> None:
    base_url = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8080"
    pixels = download("t10k-images-idx3-ubyte.gz", 16).reshape(-1, 784)
    labels = download("t10k-labels-idx1-ubyte.gz", 8)
    images = (pixels / 255 - 0.1307) / 0.3081  # the normalisation from the model card
    predicted = [
        label
        for start in range(0, len(images), BATCH)
        for label in classify(base_url, images[start : start + BATCH])
    ]
    accuracy = np.mean(np.array(predicted) == labels)
    print(f"accuracy: {accuracy:.4f} on {len(labels)} images")
    if accuracy < 0.95:
        sys.exit("accuracy is below 0.95")


if __name__ == "__main__":
    main()
