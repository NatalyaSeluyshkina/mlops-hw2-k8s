#!/usr/bin/env bash
# Create the kind cluster with metrics-server, build both image versions and load them.
# Safe to run again: it keeps an existing cluster and refreshes the images.
set -euo pipefail
cd "$(dirname "$0")/.."

cluster=mlops
if ! kind get clusters 2>/dev/null | grep -qx "$cluster"; then
  kind create cluster --config cluster/kind.yaml --wait 180s
fi
kubectl config use-context "kind-$cluster"
kubectl apply -k cluster
kubectl -n kube-system rollout status deployment/metrics-server --timeout=180s

for version in 2.0.0 2.1.0; do
  docker build --provenance=false --build-arg APP_VERSION="$version" -t "mnist-oip:$version" .
done
kind load docker-image mnist-oip:2.0.0 mnist-oip:2.1.0 --name "$cluster"
