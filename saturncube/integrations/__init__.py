"""Optional integrations with other ecosystems: Hugging Face Transformers, PEFT, MLflow and OpenCV.

Nothing here is imported by ``import saturncube``: each integration imports its third-party package lazily,
inside the function that needs it, and raises an ImportError that names the extra to install. Install one with
``pip install "saturncube[huggingface]"``, ``"saturncube[peft]"``, ``"saturncube[mlflow]"`` or
``"saturncube[opencv]"``.

The architectural rule: SaturnCube integrates with these ecosystems without depending on them. They add
capabilities; numpy and torch stay the only hard dependencies, and every integration has a clear error when
its package is missing.
"""
from __future__ import annotations

import importlib


def optional_import(package, extra, purpose):
    """Import an optional third-party package, or raise an ImportError that says what to install."""
    try:
        return importlib.import_module(package)
    except ImportError as e:
        raise ImportError("%s is needed for %s but is not installed. Install it with: pip install \"saturncube[%s]\" "
                          "(or pip install %s)" % (package, purpose, extra, package)) from e


def available():
    """{integration: whether its package can be imported} - checks without importing the packages."""
    import importlib.util
    return {name: importlib.util.find_spec(pkg) is not None
            for name, pkg in (("huggingface", "transformers"), ("peft", "peft"), ("mlflow", "mlflow"), ("opencv", "cv2"))}
