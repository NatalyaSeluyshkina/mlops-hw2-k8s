"""Check every grading criterion in a temporary namespace of the current cluster.

A more detailed companion to the course checker: it reads the same check.yaml.
Usage: uv run python scripts/check.py
"""

import json
import re
import secrets
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG = yaml.safe_load((ROOT / "check.yaml").read_text())
PORT = CONFIG["port"]
DB = CONFIG["db"]
MANIFESTS = ROOT / "k8s"
ENDPOINTS = {
    "metadata": "/v2/models/{model_name}",
    "infer": "/v2/models/{model_name}/infer",
    "server_metadata": "/v2",
}
MIN_REPLICAS, MAX_REPLICAS = 2, 3
NAMESPACE = f"inference-check-{secrets.token_hex(3)}"
SELECTOR = "app=inference"

LOAD = """
import sys, threading, urllib.request
url, body = sys.argv[1], sys.argv[2].encode()
def run():
    while True:
        try:
            request = urllib.request.Request(url, body, {"Content-Type": "application/json"})
            urllib.request.urlopen(request, timeout=10).read()
        except OSError:
            pass
for _ in range(16):
    threading.Thread(target=run).start()
"""


def kubectl(*args: str, stdin: str | None = None, check: bool = True) -> str:
    command = ["kubectl", "-n", NAMESPACE, *args]
    result = subprocess.run(command, input=stdin, capture_output=True, text=True, check=False)
    if check and result.returncode:
        raise RuntimeError(f"kubectl {' '.join(args)[:200]}: {result.stderr.strip()}")
    return result.stdout


def get(*args: str) -> dict:
    return json.loads(kubectl("get", *args, "-o", "json"))


def expect(condition: object, message: str) -> None:
    if not condition:
        raise AssertionError(message)
    print(f"  ok: {message}", flush=True)


def wait(condition: Callable[[], object], message: str, timeout: int = 120) -> None:
    start = time.monotonic()
    while not condition():
        if time.monotonic() - start > timeout:
            raise AssertionError(f"timed out after {timeout} s: {message}")
        time.sleep(1)
    print(f"  ok: {message} ({time.monotonic() - start:.0f} s)", flush=True)


def is_ready(pod: dict) -> bool:
    conditions = pod["status"].get("conditions", [])
    return any(c["type"] == "Ready" and c["status"] == "True" for c in conditions)


def pods() -> list[dict]:
    return get("pods", "-l", SELECTOR)["items"]


def settled(count: int) -> bool:
    """Exactly this many pods, all ready, none of them on the way out."""
    current = pods()
    return len(current) == count and all(
        is_ready(pod) and "deletionTimestamp" not in pod["metadata"] for pod in current
    )


@contextmanager
def forwarded(target: str):
    process = subprocess.Popen(
        ["kubectl", "-n", NAMESPACE, "port-forward", target, f":{PORT}"],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        port = re.search(r"127\.0\.0\.1:(\d+)", process.stdout.readline())
        expect(port, f"port-forward to {target}")
        yield f"http://127.0.0.1:{port[1]}"
    finally:
        process.terminate()
        process.wait()


def call(base: str, endpoint: str, model: str, body: str | None = None) -> dict:
    url = base + ENDPOINTS[endpoint].format(model_name=model)
    data = body.encode() if body else None
    request = urllib.request.Request(url, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=10) as response:
        return json.load(response)


def label(answer: dict) -> int:
    return next(output["data"][0] for output in answer["outputs"] if output["name"] == "label")


def manifest(kind: str, name: str) -> dict:
    return next(
        document
        for path in sorted(MANIFESTS.glob("*.yaml"))
        for document in yaml.safe_load_all(path.read_text())
        if document["kind"] == kind and document["metadata"]["name"] == name
    )


MODEL = manifest("ConfigMap", "inference-config")["data"]["MODEL_NAME"]
REQUEST = (ROOT / CONFIG["request"]).read_text()
IMAGE = manifest("Deployment", "inference")["spec"]["template"]["spec"]["containers"][0]["image"]


def deploy() -> None:
    """Start the replicas before the Job to see that they wait for the model."""
    allowed = kubectl("auth", "can-i", "*", "*", "--all-namespaces", check=False).strip()
    expect(allowed == "yes", "the current user is a cluster admin")

    kubectl("create", "namespace", NAMESPACE)
    documents = [
        document
        for path in sorted(MANIFESTS.glob("*.yaml"))
        for document in yaml.safe_load_all(path.read_text())
    ]
    for document in documents:
        if document["kind"] == "Secret":  # a password that exists only for this run
            document["stringData"] = {"DB_PASSWORD": secrets.token_urlsafe(16)}
    job = next(document for document in documents if document["kind"] == "Job")
    documents.remove(job)
    kubectl("apply", "-f", "-", stdin=yaml.safe_dump_all(documents))

    def started() -> bool:
        statuses = [pod["status"].get("containerStatuses", [{}])[0] for pod in pods()]
        return len(statuses) == 2 and all(s.get("started") for s in statuses)

    wait(started, "both containers run without the model", 180)
    time.sleep(25)
    expect(not any(is_ready(pod) for pod in pods()), "no replica is Ready before the model exists")
    restarts = [pod["status"]["containerStatuses"][0]["restartCount"] for pod in pods()]
    expect(restarts == [0, 0], "the liveness probe does not restart the waiting replicas")

    kubectl("apply", "-f", "-", stdin=yaml.safe_dump(job))
    wait(lambda: get("job", "model-download")["status"].get("succeeded"), "the Job has finished")
    print("  " + kubectl("logs", "job/model-download").strip())
    wait(lambda: settled(2), "two replicas are Ready")
    kubectl("rollout", "status", "deployment/feature-db", "--timeout=180s")


def deployment_spec() -> None:
    deployment = get("deployment", "inference")
    container = deployment["spec"]["template"]["spec"]["containers"][0]
    expect(deployment["spec"]["replicas"] == 2, "replicas: 2")
    tag = container["image"].rpartition(":")[2]
    expect(tag not in ("", "latest") or "@sha256:" in container["image"], f"image {IMAGE}")
    for kind in ("requests", "limits"):
        expect({"cpu", "memory"} <= set(container["resources"][kind]), f"CPU and memory {kind}")
    expect("readinessProbe" in container and "livenessProbe" in container, "both probes are set")


def access() -> None:
    expect(get("service", "inference")["spec"]["type"] == "ClusterIP", "ClusterIP Service")
    path = ENDPOINTS["metadata"].format(model_name=MODEL)
    url = f"http://inference.{NAMESPACE}.svc.cluster.local:{PORT}{path}"
    code = f"import urllib.request as r; print(r.urlopen('{url}', timeout=10).read().decode())"
    image = f"--image={IMAGE}"
    kubectl("run", "dns", image, "--restart=Never", "--command", "--", "python", "-c", code)
    wait(lambda: get("pod", "dns")["status"]["phase"] in ("Succeeded", "Failed"), "the DNS pod ran")
    expect(json.loads(kubectl("logs", "dns"))["name"] == MODEL, f"{url} answers from another Pod")
    with forwarded("service/inference") as base:
        expect(call(base, "metadata", MODEL)["name"] == MODEL, "metadata through port-forward")
        expect(label(call(base, "infer", MODEL, REQUEST)) == 7, "inference through port-forward")


def rename(name: str) -> None:
    patch = json.dumps({"data": {"MODEL_NAME": name}})
    kubectl("patch", "configmap", "inference-config", "--type=merge", "-p", patch)
    restart()


def restart() -> None:
    kubectl("rollout", "restart", "deployment/inference")
    kubectl("rollout", "status", "deployment/inference", "--timeout=180s")
    wait(lambda: settled(2), "two replicas after the restart")


def config_map() -> None:
    env = get("deployment", "inference")["spec"]["template"]["spec"]["containers"][0]["env"]
    sources = {
        e["name"]: e.get("valueFrom", {}).get("configMapKeyRef", {}).get("name") for e in env
    }
    for key in ("MODEL_NAME", "MODEL_PATH"):
        expect(sources[key] == "inference-config", f"{key} comes from the ConfigMap")
    rename("renamed-model")
    with forwarded("service/inference") as base:
        expect(
            call(base, "metadata", "renamed-model")["name"] == "renamed-model", "new name is used"
        )
        answer = call(base, "infer", "renamed-model", REQUEST)
        expect(answer["model_name"] == "renamed-model", "inference works under the new name")
    rename(MODEL)


def volume() -> None:
    path = get("configmap", "inference-config")["data"]["MODEL_PATH"]

    def file_stat(pod: str) -> str:
        return kubectl("exec", pod, "--", "stat", "-c", "%i %s %Y", path)

    before = {}
    for pod in pods():
        name = pod["metadata"]["name"]
        before[name] = file_stat(name)
        write = kubectl("exec", name, "--", "sh", "-c", "touch /models/x 2>&1; true")
        expect("Read-only file system" in write, f"{name}: the volume is read-only")
        with forwarded(f"pod/{name}") as base:
            expect(label(call(base, "infer", MODEL, REQUEST)) == 7, f"{name}: inference")

    victim = next(iter(before))
    kubectl("delete", "pod", victim, "--wait=false")
    wait(lambda: victim not in {pod["metadata"]["name"] for pod in pods()}, f"{victim} is deleted")
    wait(lambda: settled(2), "the Deployment is back to two Ready replicas")
    fresh = next(p["metadata"]["name"] for p in pods() if p["metadata"]["name"] not in before)
    expect(file_stat(fresh) == before[victim], f"{fresh} uses the same file (inode, size, mtime)")
    expect(
        len(get("pods", "-l", "app=model-download")["items"]) == 1, "nothing was downloaded again"
    )
    with forwarded(f"pod/{fresh}") as base:
        expect(label(call(base, "infer", MODEL, REQUEST)) == 7, f"{fresh}: inference")


def update_and_rollback() -> None:
    old_version = IMAGE.rpartition(":")[2]
    new_version = CONFIG["updateImage"].rpartition(":")[2]

    def versions(expected: str) -> None:
        kubectl("rollout", "status", "deployment/inference", "--timeout=180s")
        wait(lambda: settled(2), "two replicas after the rollout")
        with forwarded("service/inference") as base:
            version = call(base, "server_metadata", MODEL)["version"]
            expect(version == expected, f"the metadata report version {version}")
            service_version = call(base, "metadata", MODEL)["properties"]["service_version"]
            expect(service_version == expected, "and so do the model metadata")

    versions(old_version)
    kubectl("set", "image", "deployment/inference", f"inference={CONFIG['updateImage']}")
    versions(new_version)
    kubectl("rollout", "undo", "deployment/inference")
    versions(old_version)


def autoscaling() -> None:
    def status(key: str) -> int:
        return get("hpa", "inference")["status"].get(key, 0)

    def has_metrics() -> bool:
        metrics = get("hpa", "inference")["status"].get("currentMetrics") or []
        return any(
            "averageUtilization" in m.get("resource", {}).get("current", {}) for m in metrics
        )

    wait(has_metrics, "the HPA sees CPU metrics", 180)
    expect(status("currentReplicas") == 2, "two replicas without load")
    url = f"http://inference:{PORT}" + ENDPOINTS["infer"].format(model_name=MODEL)
    image = f"--image={IMAGE}"
    command = ["--command", "--", "python", "-c", LOAD, url, REQUEST]
    kubectl("run", "load", image, "--restart=Never", *command)
    wait(lambda: settled(MAX_REPLICAS), "three Ready replicas under load", 240)
    time.sleep(30)
    expect(settled(MAX_REPLICAS), "still exactly three, all Ready, after 30 s more")
    restarts = [pod["status"]["containerStatuses"][0]["restartCount"] for pod in pods()]
    expect(not any(restarts), "no replica was restarted under load")
    kubectl("delete", "pod", "load", "--grace-period=0", "--force")
    wait(lambda: settled(MIN_REPLICAS), "two replicas after the load stops", 400)


def feature_store() -> None:
    body = (ROOT / DB["request"]).read_text()
    expect(body.count("entity_id") == 1, "the request carries an entity_id and no pixels")
    database = f"deployment/{DB['deployment']}"

    def output(answer: dict) -> list:
        return next(o["data"] for o in answer["outputs"] if o["name"] == DB["output"])

    with forwarded("service/inference") as base:
        before = output(call(base, "infer", MODEL, body))
        expect(before == DB["before"], f"{DB['output']} is {before} before the change")
        reply = kubectl("exec", database, "-c", DB["container"], "--", *DB["mutate"])
        expect(reply.strip() == "OK", f"{' '.join(DB['mutate'][:2])} answered OK")
        after = output(call(base, "infer", MODEL, body))
        expect(after == DB["after"], f"after the change the same request gives {after}")

        kubectl("scale", database, "--replicas=0")
        wait(lambda: not get("pods", "-l", "app=feature-db")["items"], "the database is down")
        expect(label(call(base, "infer", MODEL, REQUEST)) == 7, "pixel requests work without it")
        try:
            call(base, "infer", MODEL, body)
            code = 200
        except urllib.error.HTTPError as error:
            code = error.code
        expect(code == 503, "entity_id requests get a 503")
        kubectl("scale", database, "--replicas=1")


CHECKS = {
    "Deployment, Job, readiness": deploy,
    "Replicas, image, resources, probes": deployment_spec,
    "Service: DNS, metadata, inference": access,
    "ConfigMap: changing MODEL_NAME": config_map,
    "PVC and self-healing": volume,
    "Extra: update and rollback": update_and_rollback,
    "Extra: feature store": feature_store,
    "Extra: HPA": autoscaling,
}


def main() -> None:
    print(f"context {kubectl('config', 'current-context').strip()}, namespace {NAMESPACE}")
    failed = []
    try:
        for title, check in CHECKS.items():
            print(f"\n{title}", flush=True)
            try:
                check()
            except (AssertionError, RuntimeError, OSError, LookupError) as error:
                print(f"  FAILED: {type(error).__name__}: {error}", flush=True)
                failed.append(title)
                if check is deploy:
                    print(kubectl("get", "pods,job,pvc,events", check=False))
                    break
    finally:
        kubectl("delete", "namespace", NAMESPACE, "--wait=false", check=False)
    if failed:
        sys.exit(f"\nfailed: {', '.join(failed)}")
    print("\nall checks passed")


if __name__ == "__main__":
    main()
