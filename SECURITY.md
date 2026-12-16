# Security

## Reporting a vulnerability

Please report security problems **privately**, not in a public issue. Use GitHub's private vulnerability reporting:
on the repository page open the **Security** tab and choose **Report a vulnerability**. If that option is not available,
open an issue that says only that you have a security report and ask for a private way to send it; do not include details.

## What to know before you use SaturnCube

- **Loading a model file can run code.** `Model.load(path)` reads the file with `torch.load(..., weights_only=False)`, which
  unpickles arbitrary Python objects. Only load model files that you created or that come from a source you trust.
- **Sentinel runs the code it checks.** `saturncube-sentinel` executes your tests and models in child processes. It removes
  environment variables that look like secrets and applies time limits, but it is **not a sandbox**: the processes run with your
  permissions and network access. Run untrusted code in a container or a virtual machine.
- **Documentation examples download nothing.** The tutorials use datasets bundled with scikit-learn or generate their own data.

## Supported versions

SaturnCube is alpha software (0.x). Fixes are made on the `main` branch; there are no long-term supported releases yet.
