"""The VisionLab pilot runs end to end on synthetic data (slow: it trains tiny models for one epoch)."""
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.mark.slow
def test_the_pilot_runs_synthetic_end_to_end(tmp_path):
    pytest.importorskip("cv2")
    r = subprocess.run([sys.executable, os.path.join(ROOT, "examples", "visionlab_pilot.py"), "--synthetic",
                        "--epochs", "1", "--results-dir", str(tmp_path)],
                       capture_output=True, text=True, cwd=ROOT, timeout=900)
    assert r.returncode == 0, (r.stdout + r.stderr)[-2000:]
    assert "wrote" in r.stdout and os.path.isfile(os.path.join(str(tmp_path), "synthetic", "manifest.json"))
