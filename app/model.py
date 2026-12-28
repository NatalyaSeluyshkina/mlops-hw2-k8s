"""dacorvo/mnist-mlp: a three-layer MLP, evaluated with plain numpy."""

from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

INPUT_SIZE = 784
CLASSES = 10


class MnistMlp:
    def __init__(self, path: Path) -> None:
        # float64 keeps every finite FP32 input finite all the way to the softmax.
        weights = {name: tensor.astype(np.float64) for name, tensor in load_file(path).items()}
        self._layers = [
            (weights[f"{name}.weight"].T, weights[f"{name}.bias"])
            for name in ("input_layer", "mid_layer", "output_layer")
        ]

    def predict(self, images: np.ndarray) -> np.ndarray:
        """Map normalised images [batch, 784] to class probabilities [batch, 10]."""
        x = images
        for weight, bias in self._layers[:-1]:
            x = np.maximum(x @ weight + bias, 0)
        weight, bias = self._layers[-1]
        logits = x @ weight + bias
        logits -= logits.max(axis=1, keepdims=True)
        exponents = np.exp(logits)
        return exponents / exponents.sum(axis=1, keepdims=True)
