"""sc.rust, sc.serving, sc.docker and sc.kubernetes. External tools are only run when present."""
import importlib.util
import json
import os
import runpy
import shutil

import numpy as np
import pytest

import saturncube as sc
from saturncube.integrations import docker, kubernetes, rust

RUST = """/* a URL http://x in a /* nested */ comment: pub fn not_this() */
// pub fn nor_this() {}
pub struct S;
impl S { pub fn method(&self) -> i32 { 1 } }
const TEXT: &str = "pub fn nope() {";
fn helper(x: f64) -> f64 { x * x }
pub fn distance(a: f64, b: f64) -> f64 { (helper(a) + helper(b)).sqrt() }
#[pyo3::pyfunction]
#[pyo3(signature = (values))]
pub fn total(values: Vec<f64>) -> f64 { let _open = '{'; values.iter().sum() }
"""


def test_only_top_level_public_functions_are_exported():
    assert [name for _, name in rust._exports(RUST)] == ["distance", "total"]
    wrapped = rust._wrap(RUST, "m")
    assert wrapped.count("#[pyo3::pyfunction]") == 2  # one added, one already there
    with pytest.raises(ValueError, match="generic"):
        rust._exports("pub fn f<T>(x: T) -> T { x }")
    with pytest.raises(ValueError, match="no top-level"):
        rust._wrap("fn private() {}", "m")


@pytest.mark.skipif(not (shutil.which("cargo") and importlib.util.find_spec("maturin")), reason="needs Rust and maturin")
def test_rust_file_compiles_and_imports(tmp_path):
    path = tmp_path / "ops.rs"
    path.write_text(RUST, encoding="utf-8")
    module = sc.rust.load(str(path), cache_dir=str(tmp_path / "cache"))
    assert module.distance(3.0, 4.0) == 5.0 and module.total([1.5, 2.5]) == 4.0
    assert rust.build(str(path), cache_dir=str(tmp_path / "cache")) == module.__file__


@pytest.fixture
def saved(tmp_path):
    X = np.random.default_rng(0).normal(size=(80, 3)).astype(np.float32)
    model = sc.MLP(hidden=(8,), epochs=2, seed=0, device="cpu").fit(X, (X[:, 0] > 0).astype(int))
    model.save(str(tmp_path / "model.pt"))
    return model, X, str(tmp_path / "model.pt")


def test_the_generated_app_serves_the_saved_model(saved, tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    model, X, path = saved
    folder = sc.docker.init(path, folder=str(tmp_path / "deploy"))
    monkeypatch.chdir(folder)
    client = TestClient(runpy.run_path("app.py")["app"])  # the file the container runs
    assert client.get("/health").json()["status"] == "ok"
    answer = client.post("/predict", json={"inputs": X[:4].tolist()})
    assert answer.json()["predictions"] == model.predict(X[:4]).tolist()
    for bad in ({}, {"inputs": [[1, 2]]}, {"inputs": []}, {"inputs": "text"}):
        assert client.post("/predict", json=bad).status_code == 422


def test_docker_init_writes_files_and_does_not_overwrite(saved, tmp_path, monkeypatch):
    folder = str(tmp_path / "deploy")
    sc.docker.init(saved[2], folder=folder)
    assert "USER 10001" in open(os.path.join(folder, "Dockerfile")).read()
    assert "saturncube==%s" % sc.__version__ in open(os.path.join(folder, "requirements.txt")).read()
    with pytest.raises(FileExistsError):
        sc.docker.init(saved[2], folder=folder)
    with pytest.raises(ValueError, match="model class"):
        sc.docker.init(saved[2], model="nope", folder=folder, overwrite=True)
    commands = []
    monkeypatch.setattr(docker, "_run", lambda command, hint: commands.append(command))
    docker.build(folder, "m:1")
    docker.run("m:1", port=9000)
    assert commands[0] == ["docker", "build", "-t", "m:1", folder]
    assert "127.0.0.1:9000:8000" in commands[1]


def test_kubernetes_manifest_and_commands(tmp_path, monkeypatch):
    path = sc.kubernetes.write(str(tmp_path / "m.json"), image="r/m:1", name="my-model", replicas=2)
    deployment, service = json.load(open(path))["items"]
    assert deployment["spec"]["replicas"] == 2 and service["spec"]["ports"][0]["targetPort"] == 8000
    with pytest.raises(ValueError, match="name"):
        sc.kubernetes.manifest("i", "Bad_Name")
    with pytest.raises(ValueError, match="context"):
        sc.kubernetes.deploy(path, context="")
    commands = []
    monkeypatch.setattr(kubernetes, "run", lambda command, hint: commands.append(command))
    sc.kubernetes.deploy(path, context="test", dry_run=True)
    assert commands == [["kubectl", "--context", "test", "--namespace", "default", "apply", "-f", path,
                         "--dry-run=server"]]


def test_a_missing_tool_is_reported_with_how_to_install_it():
    from saturncube.integrations._commands import run
    with pytest.raises(RuntimeError, match="install me"):
        run(["no-such-tool-here"], "install me")
