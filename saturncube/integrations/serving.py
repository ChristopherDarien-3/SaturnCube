"""Serve a saved tabular model over HTTP with FastAPI (``pip install "saturncube[serve]"``).

    model.save("model.pt")
    sc.serving.serve("model.pt", model="MLP")            # http://127.0.0.1:8000/docs
    # curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d '{"inputs": [[0.1, 0.2]]}'

Loading a model file runs pickle: serve only files you made or trust. There is no authentication.
"""
from __future__ import annotations

import numpy as np

from . import optional_import


def create_app(path, model="MLP", device="cpu", max_rows=1000):
    """A FastAPI app with GET /health and POST /predict. `model` is the class name the file was saved from."""
    fastapi = optional_import("fastapi", "serve", "serving a model")
    import saturncube
    cls = getattr(saturncube, model, None)
    if not (isinstance(cls, type) and issubclass(cls, saturncube.BaseModel)):
        raise ValueError("%r is not a SaturnCube model class" % model)
    loaded = cls.load(path, device=device)
    app = fastapi.FastAPI(title="SaturnCube " + model)

    @app.get("/health")
    def health():
        return {"status": "ok", "model": model}

    @app.post("/predict")
    def predict(body: dict = fastapi.Body(...)):
        try:
            x = np.asarray(body["inputs"], dtype=np.float32)
            if x.ndim < 2 or not len(x) or len(x) > max_rows or not np.isfinite(x).all():
                raise ValueError("inputs must be 1 to %d rows of finite numbers" % max_rows)
            if x.ndim == 2 and x.shape[1] != loaded.input_dim:
                raise ValueError("each row needs %d values, got %d" % (loaded.input_dim, x.shape[1]))
            return {"predictions": np.asarray(loaded.predict(x)).tolist()}
        except KeyError:
            raise fastapi.HTTPException(422, 'send {"inputs": [[...], ...]}') from None
        except (TypeError, ValueError, RuntimeError) as e:
            raise fastapi.HTTPException(422, str(e)) from None

    return app


def serve(path, model="MLP", host="127.0.0.1", port=8000, device="cpu"):
    """Run the app with uvicorn until interrupted. host="0.0.0.0" exposes it to your network."""
    uvicorn = optional_import("uvicorn", "serve", "serving a model")
    uvicorn.run(create_app(path, model, device), host=host, port=port)
