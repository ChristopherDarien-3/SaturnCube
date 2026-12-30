# Rust and deployment

Four optional helpers that sit on top of existing tools. SaturnCube works without any of them. Each writes ordinary files
or runs the ordinary command, so you can leave the helper behind whenever you need more.

| Helper | Does | Needs |
|---|---|---|
| `sc.rust` | builds your `.rs` file into a Python module with PyO3 and maturin | Rust from <https://rustup.rs>, `saturncube[rust]` |
| `sc.serving` | serves a saved tabular model over HTTP | `saturncube[serve]` |
| `sc.docker` | writes a Dockerfile and app for a saved model, builds and runs it | Docker |
| `sc.kubernetes` | writes a Deployment and Service, applies them with kubectl | kubectl and a cluster |

## Rust

Write normal Rust. Every top-level `pub fn` is exported:

```rust
// fast_ops.rs
pub fn distance(a: f64, b: f64) -> f64 { (a * a + b * b).sqrt() }
```

```python no-run
import saturncube as sc

ops = sc.rust.load("fast_ops.rs")
print(ops.distance(3.0, 4.0))  # 5.0
```

The first build takes much longer than later ones. An unchanged file is not rebuilt. Add crates with
`sc.rust.load(path, dependencies={"rayon": "1"})`. PyO3 converts the types, so only types PyO3 supports work; generic
functions cannot be exported, and `pub async fn` and `pub unsafe fn` are skipped. Python code is not translated to Rust.
Building runs code on your machine, so only load Rust you trust. Rust is not automatically faster than PyTorch or NumPy:
measure.

## Serve, containerize, deploy

```python no-run
import saturncube as sc

model.save("model.pt")
sc.serving.serve("model.pt", model="MLP")          # try it at http://127.0.0.1:8000/docs

sc.docker.init("model.pt", model="MLP", folder="deploy")
sc.docker.build("deploy", tag="my-model:1")
sc.docker.run("my-model:1")

sc.kubernetes.write("model.json", image="registry.example.com/my-model:1", name="my-model")
sc.kubernetes.deploy("model.json", context="docker-desktop", dry_run=True)
sc.kubernetes.deploy("model.json", context="docker-desktop")
```

The image installs this SaturnCube version from PyPI, so it must be published there. To test an unpublished version, build
a wheel and pass `requirement="dist/saturncube-....whl"` to `init`. Push the image to a registry your cluster can reach
before deploying.

The manifest can be inspected before anything touches a cluster:

```python
import saturncube as sc

text = sc.kubernetes.manifest("my-model:1", name="my-model", replicas=2)
print(text[:60])
```

## Safety and limits

- A model file is a pickle. Loading it can run code, so serve only files you made or trust.
- The API has **no authentication**. It listens on your own computer by default, and the Kubernetes service is internal
  to the cluster. Add authentication and TLS before exposing it.
- Serving covers tabular models saved with `model.save`, on CPU. No GPU images, autoscaling, Helm chart or distributed
  training.
- Tested on Linux: Rust builds, the HTTP server and the Kubernetes schema. Docker builds and a real cluster have **not**
  been tested.
