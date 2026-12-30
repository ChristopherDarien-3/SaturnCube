"""Put a saved model in a container. init() writes ordinary files you can read and edit; build() and run() call Docker.

    model.save("model.pt")
    sc.docker.init("model.pt", model="MLP", folder="deploy")
    sc.docker.build("deploy", tag="my-model:1")
    sc.docker.run("my-model:1", port=8000)

Needs Docker (https://docs.docker.com/get-docker/). The image serves the model with sc.serving, on CPU.
"""
from __future__ import annotations

import os
import shutil

from ._commands import run as _run

_HINT = "Install Docker from https://docs.docker.com/get-docker/ and start it."
_DOCKERFILE = """FROM python:%(python)s-slim
WORKDIR /app
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY . .
RUN pip install --no-cache-dir -r requirements.txt
USER 10001
EXPOSE %(port)d
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "%(port)d"]
"""


def init(model_path, model="MLP", folder="deploy", requirement=None, python="3.12", port=8000, overwrite=False):
    """Write Dockerfile, app.py, requirements.txt, .dockerignore and a copy of the model into `folder`.
    requirement: how the image installs SaturnCube; default is this version from PyPI, or give a .whl file to copy in."""
    import saturncube
    if not os.path.isfile(model_path):
        raise FileNotFoundError(model_path)
    cls = getattr(saturncube, model, None)
    if not (isinstance(cls, type) and issubclass(cls, saturncube.BaseModel)):
        raise ValueError("%r is not a SaturnCube model class" % model)
    names = ["Dockerfile", "app.py", "requirements.txt", ".dockerignore", "model.pt"]
    existing = [n for n in names if os.path.exists(os.path.join(folder, n))]
    if existing and not overwrite:
        raise FileExistsError("%s already has %s; pass overwrite=True to replace" % (folder, ", ".join(existing)))
    os.makedirs(folder, exist_ok=True)
    if requirement is None:
        requirement = "saturncube==%s" % saturncube.__version__
    elif requirement.endswith(".whl"):
        shutil.copy(requirement, folder)
        requirement = "./" + os.path.basename(requirement)
    shutil.copyfile(model_path, os.path.join(folder, "model.pt"))
    files = {"Dockerfile": _DOCKERFILE % {"python": python, "port": port},
             "app.py": "from saturncube import serving\n\napp = serving.create_app(\"model.pt\", model=%r)\n" % model,
             "requirements.txt": "%s\nfastapi\nuvicorn\n" % requirement,
             ".dockerignore": "__pycache__\n*.pyc\n.git\n"}
    for name, text in files.items():
        with open(os.path.join(folder, name), "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
    return folder


def build(folder="deploy", tag="saturncube-model:latest"):
    _run(["docker", "build", "-t", tag, folder], _HINT)
    return tag


def run(tag, port=8000, container_port=8000, detach=True):
    """Start the image, reachable only from this computer."""
    _run(["docker", "run", "--rm"] + (["-d"] if detach else []) + ["-p", "127.0.0.1:%d:%d" % (port, container_port), tag],
         _HINT)
