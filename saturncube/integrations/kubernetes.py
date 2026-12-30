"""Deploy a model image to Kubernetes with kubectl: a Deployment and an in-cluster Service.

    sc.kubernetes.write("model.json", image="registry.example.com/my-model:1", name="my-model")
    sc.kubernetes.deploy("model.json", context="docker-desktop", dry_run=True)   # check first
    sc.kubernetes.deploy("model.json", context="docker-desktop")

You name the cluster (`context`) every time, so a deploy never goes to whichever cluster happens to be selected.
The cluster must be able to pull the image. The service is not exposed outside the cluster and has no authentication.
"""
from __future__ import annotations

import json
import re

from ._commands import run

_HINT = "Install kubectl from https://kubernetes.io/docs/tasks/tools/."


def manifest(image, name, replicas=1, port=8000, cpu="1", memory="2Gi"):
    """The Deployment and Service as JSON text (kubectl reads JSON as it reads YAML)."""
    if not re.fullmatch(r"[a-z]([-a-z0-9]{0,61}[a-z0-9])?", name):
        raise ValueError("name must be lowercase letters, digits and '-', starting with a letter; got %r" % name)
    if not image or replicas < 0:
        raise ValueError("give an image and replicas >= 0")
    labels = {"app": name}
    probe = {"httpGet": {"path": "/health", "port": port}, "periodSeconds": 10}
    container = {"name": name, "image": image, "ports": [{"containerPort": port}],
                 "resources": {"requests": {"cpu": cpu, "memory": memory}, "limits": {"cpu": cpu, "memory": memory}},
                 "readinessProbe": probe, "livenessProbe": dict(probe, initialDelaySeconds=30),
                 "securityContext": {"allowPrivilegeEscalation": False, "runAsNonRoot": True, "runAsUser": 10001,
                                     "capabilities": {"drop": ["ALL"]}}}
    deployment = {"apiVersion": "apps/v1", "kind": "Deployment", "metadata": {"name": name, "labels": labels},
                  "spec": {"replicas": replicas, "selector": {"matchLabels": labels},
                           "template": {"metadata": {"labels": labels}, "spec": {"containers": [container]}}}}
    service = {"apiVersion": "v1", "kind": "Service", "metadata": {"name": name, "labels": labels},
               "spec": {"selector": labels, "ports": [{"port": 80, "targetPort": port}]}}
    return json.dumps({"apiVersion": "v1", "kind": "List", "items": [deployment, service]}, indent=2) + "\n"


def write(path, image, name, **options):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(manifest(image, name, **options))
    return path


def _kubectl(verb, path, context, namespace, extra=()):
    if not context:
        raise ValueError("context is required: see `kubectl config get-contexts`")
    run(["kubectl", "--context", context, "--namespace", namespace, verb, "-f", path] + list(extra), _HINT)


def deploy(path, context, namespace="default", dry_run=False):
    """kubectl apply. dry_run=True asks the cluster to validate without changing anything."""
    _kubectl("apply", path, context, namespace, ["--dry-run=server"] if dry_run else [])


def delete(path, context, namespace="default"):
    _kubectl("delete", path, context, namespace)
