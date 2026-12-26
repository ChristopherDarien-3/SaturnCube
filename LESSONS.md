# Lessons from SaturnCube

A handoff document for AI assistants (and the maintainer) working on SaturnCube. It collects what was
learned while building it, the mistakes that were made, and the fix for each so it does not happen again.
Read this before changing the tree; it is cheaper than repeating the mistakes.

The project's other handoff files: `TODO.md` (what is open), `SATURNCUBE_PROJECT_STATE.json` (machine-readable
state), `SATURNCUBE_MASTER_PROMPT.md` (the narrative brief).

## 1. The short list

1. Run it before you claim it. A test, a benchmark, the real artifact - not "it compiles".
2. Run the long test suite **last**, or on a copy: no tree edits while it runs (some tests spawn subprocesses
   that re-import the tree).
3. A script outside the repository starts with `sys.path.insert(0, repo_root)`, or it may import an old copy
   of the package that sits next to it.
4. A threshold is a measurement, not a wish. Set it from numbers across platforms, with margin.
5. Before "fixing" the code, check the test's own math. Several failures were wrong expectations.
6. Generated documentation must not depend on import order or ambient state.
7. Names must not shadow each other (a parameter `rope` hid the function `rope`).
8. Test function names are Python identifiers: no hyphens.
9. On Windows: no `resource` module, `psapi` for memory, `taskkill /T` for process trees, `-X utf8` for the
   child's text encoding. Never assume POSIX.
10. PyPI versions are immutable: a re-upload fails with "File already exists". Bump the version.
11. Keep the handoff files current. The next assistant has no memory of this conversation.
12. Honesty over perfection: say what was not verified, keep negative results.

## 2. Mistakes made here, and the fix

| Mistake | Root cause | Fix that was applied | Rule to remember |
|---|---|---|---|
| A catalog script generated 143 entries instead of 144 and old `###` headings | It ran from the system temp directory, whose folder held an **old copy of `saturncube`**, and `sys.path[0]` is the script's directory | Insert the repo root at `sys.path[0]` in every outside script | An outside script must pin the repo root before importing the package |
| `"%%writefile %s" % name` wrote `%writefile` | `%`-formatting turns `%%` into `%` | Concatenate the string instead | Do not `%`-format text that contains `%%` |
| A test named `..._lower-right_...` broke collection | Hyphens are not allowed in identifiers | Renamed to `lower_right` | Test names are identifiers; ids come from parametrization |
| `TypeError: 'bool' object is not callable` inside attention | The parameter `rope=False` shadowed the function `rope()` | Renamed the function to `apply_rope` | Check for name shadowing when a call fails on a bool |
| Two RoPE test assertions failed | The expectations ignored absolute positions (slicing shifts the angle) | Reasoned the indices through, fixed the tests | A failing test is a claim about the code *and* about the test: check both |
| An ALiBi test compared the wrong slice | Compared columns of one tensor with rows of another | Compared `shifted` with `full[:, seen:, :]` | Check shapes first; a broadcast error is a design error |
| `_rss_mb()` returned 0 on Windows | ctypes' default prototypes truncated the 64-bit process handle to `c_int` | Set `argtypes`/`restype` on `GetCurrentProcess` and `GetProcessMemoryInfo` | ctypes calls need explicit prototypes for 64-bit handles |
| The stall watchdog killed a healthy worker | The worker's empty progress file counted as progress (`-1 != 0`), so the startup import counted as a stall; a 6 s stall was also too tight for a slow laptop | Only count real growth (`size > last_size`), add a startup grace, and give the test a realistic stall | Timing tests need margin; measure what you think you measure |
| `fit_lm` showed a generic network error for a core without per-step output | `prepare()` was called with `readout="all"`, so `SeqNet` raised before `fit_lm`'s own clearer check | Build with a safe readout, check `core.no_all`, then set `readout="all"` | Order validation so the most specific error wins |
| The API-reference drift test failed only in the full suite | `api_markdown()` listed submodules, which appear in the package namespace only after something imports them (`integrations` was imported by other tests) | Skip module objects in the generator | Generated docs must be a pure function of the source, not of what has been imported |
| MLflow 3 refused `./mlruns` | MLflow 3 put the filesystem store in maintenance mode | Use `mlflow.set_tracking_uri("sqlite:///...")` | Re-check third-party defaults; they change |
| The MLflow test wrote artifacts into the repo | Tracking artifacts default to `./mlruns` relative to the cwd | `monkeypatch.chdir(tmp_path)` | Tests that touch the cwd restore it and keep artifacts out of the tree |
| `HFModel.evaluate` reported 0% accuracy | It compared string labels (`"neg"`) with integer `y` | Map labels to class indices before comparing | Check dtypes of labels in metrics code |
| `write_memory` crashed with a shape error | It passed raw features to the core instead of the embedded input | `core(net.embed(...))` | A Core sees embedded inputs, not raw rows |
| `test_python_sandbox_limits` failed on Windows | It asserted a POSIX memory limit | The assertion runs only when `limits_enforced["memory"]` | Platform-only assertions need a guard, or a skip |
| Non-ASCII sandbox output was lost on Windows | The child wrote in the locale encoding (cp1252) while the parent decoded UTF-8; `-I` ignores `PYTHONIOENCODING` | Start the child with `-I -X utf8` | When parent and child exchange text, set both sides' encoding explicitly |
| The mpnn and graph_transformer graph tests failed only on some CI Pythons (0.845, 0.832 vs 0.85) | The 0.85 bar came from one lucky environment; the score moves with torch numerics and the data draw | A documented 0.8 floor for graph models | Set thresholds from the worst measured number, with margin, and say why |
| The PyPI publish job failed with "File already exists" | The same version was uploaded twice; an index never accepts a filename twice | No fix possible - version 0.8.5 is immutable; the next upload needs a new number | Bump the version; never re-run a publish for a published version |
| The docs deploy failed | GitHub Pages was never enabled, and the workflow token cannot create it ("Resource not accessible by integration") | `enablement: true` was added (it cannot succeed without admin); the real fix is Settings → Pages → Source: GitHub Actions | A repository setting cannot be fixed from code; say so plainly |
| CI logs could not be read | GitHub requires authentication for Actions logs, and there was no token | Added a CI step that emits `::error::` annotations, which are public | Prefer diagnostics that are publicly readable |
| A push was impossible | No `gh` CLI and no stored credentials | Prepared the files locally and listed exactly what to upload | Never claim an upload happened; say what is blocked and why |
| A mutation check lost the uncommitted LoRA implementation | `git checkout -- file` restores the last commit, and the fix had not been committed yet | Reapplied the edits, committed the working unit, then mutated again | Commit a working unit before any experiment that may revert it |
| `fit(max_length=...)` still truncated at 256 | the parameter reached the public method but never `_dataset` / `_encode` | passed it through and tested with `max_length=1` | A parameter is not implemented until it reaches the code that uses it |
| Class names were looked up with `np.searchsorted` | `classes_` follows `id2label`'s arbitrary order, and a binary search needs sorted input | an explicit `{label: index}` map | Do not binary-search a sequence whose order you do not control |
| Mermaid labels showed a literal `&lt;br/&gt;` | the label was escaped when building the diagram source and again when embedding it in HTML | build the source raw and escape once at insertion | Escape exactly once, at the boundary where text enters its format |
| Windows CI reported every diagram page as stale | the checkout was CRLF (`core.autocrlf=true`) while the generator writes LF, and the check compared the bytes | read with universal newlines, and pin `eol=lf` for the generated pages in `.gitattributes` | A generated file's check must not depend on the checkout's line endings |

## 3. Project knowledge worth keeping

**Architecture.** `BaseModel` is one interface over `torch.nn.Module`: subclasses implement
`build(d_in, d_out)`; `fit` infers the task from `y`, standardises inputs, builds lazily, trains through
`_fit`/`_train_batch`, and offers `predict`/`predict_proba`/`evaluate`/`save`/`load`/`prepare`.
Sequence models add `SequenceModel` (readout, `vocab_size`, `tbptt`), a `Core` (the model-specific network part)
and `SeqNet` (embedding, core, head). `sc.Architecture` stacks blocks that are `_CoreModel`s; its validation is
*measured* on a dry run (shape, width, causality by perturbation) under `torch.random.fork_rng()`.
`ArchitectureSpec` in `experiment.py` is a different, abstract graph type - do not confuse the two.

**Registry.** `@register(name, family)` fills one global `REGISTRY`; `sc.available()` hides `hidden=True`
helpers. Every registered class needs its own docstring (`inspect.getdoc` would inherit the base one, and a test
enforces the own-docstring rule). The model catalog in `docs/MODEL_CATALOG.md` is generated
(`scripts/update_catalog.py`); the API reference `docs/API.md` too (`scripts/make_api_docs.py`). Both have drift
tests. Support tiers (`sc.tier_of`: core / research / extensions) say what to expect from an entry.

**Documentation is executable.** `tests/_docrun.py` runs the code fences of the pages in `RUNNABLE`
(`tests/test_docs_examples.py`), and `scripts/fill_outputs.py` writes the real output into the
`text output` blocks. Fence words: `no-run`, `exit=N`, `file=NAME`, `text output`. After a change that
affects printed output, re-run fill_outputs; after a change that affects pages, run the docs tests.
`mkdocs.yml` is strict, and `scripts/mkdocs_hooks.py` rewrites the harness-only fence words for the site.

**Versions and releases.** `__version__` lives in `saturncube/__init__.py` and must agree with the newest
numbered `CHANGELOG.md` heading, `CITATION.cff` and the README status line (`Status: v0.8`). Sentinel's static
checks verify that. Do not bump it without a number from the user. PyPI is immutable per version.
The tree is 0.9.4; PyPI's latest release is 0.8.8.

**Sentinel** is a separate stdlib-only package in the repo. It never imports the library in its own process:
tests run in a subprocess and simulations in worker processes. Its verdicts are VERIFIED (all three stages
ran and passed), PASSED (the requested stages passed), FAILED, INCOMPLETE. The report always lists what was
NOT verified. It is not a sandbox.

**Optional integrations** (`saturncube/integrations/`) are imported lazily: `import saturncube` never imports
`transformers`, `mlflow`, `peft` or `cv2`. Extras: `huggingface`, `peft`, `mlflow`, `opencv`, `integrations`. Access them as
`sc.hf`, `sc.mlflow`, `sc.vision_io`, `sc.MLflowCallback` (a module `__getattr__`). `HFModel.fit` uses
transformers' own Trainer (which needs `accelerate`); `MLflowCallback` plugs into `fit(callbacks=)` /
`fit_lm(callbacks=)`; `HFModel.apply_lora` wraps the model with peft instead of reimplementing LoRA.
`PeftModel.save_pretrained` writes only the adapter, and transformers 5 can load such a directory natively, so
`HFModel.save` writes the adapter to `adapter/` and the base weights from `copy.deepcopy(model).unload()`: a
nested layout round-trips symmetrically and hides the mistake.

## 4. Platform notes

**Windows (the maintainer's machine).**
- `resource` does not exist: the sandbox enforces only the wall-clock limit (it warns, and `strict=True` refuses).
- Read memory with `psapi.GetProcessMemoryInfo` (with explicit ctypes prototypes), not `resource`.
- Kill process trees with `taskkill /PID <pid> /T /F`.
- Child processes need an explicit text encoding: `-X utf8` survives even `-I` (which ignores the environment).
- `opencode` is not on PATH; the desktop app's CLI is under
  `%LOCALAPPDATA%\Programs\ai.opencode.desktop\resources\opencode-cli.exe`.
- Paths: prefer the `TMP` directory for scratch scripts.

**Linux CI.** Python 3.11-3.14 (the floor is 3.11 since 2026-12-18; 3.9 and 3.10 are end-of-life and dropped).
The CPU torch index serves different torch versions per Python - behaviour can differ across them.

## 5. Anti-patterns to avoid

- Editing the tree while a long test run is active.
- Claiming "done" from a green subset when the change touches shared code.
- Lowering a threshold silently. Lower it in the open, with the measured numbers in a comment.
- Adding an abstraction before a second real need exists.
- Rebuilding what an ecosystem already has (trackers, HPO, image toolkits). Integrate instead.
- Treating a success in one environment as a guarantee in another (Python version, OS, torch build).
- Leaving `__pycache__`, `.pytest_cache`, `.sentinel` or generated reports in the delivered tree.
- Writing generated docs by hand, or by a process whose result depends on import order.
- Hiding a failure with `continue-on-error` when it is a real code failure (it is acceptable for a known
  repository-setting issue, with a comment saying why).

## 6. Still unverified (do not claim these)

- Python 3.11-3.13 and GPU: only Python 3.14 on CPU was run here.
- Remote MLflow tracking (only a local SQLite store was checked).
- Hugging Face Hub downloads (the test is opt-in; a tiny local model was used).
- The mkdocs site build in this environment (mkdocs is not installed); the CI docs job does build it.
- Real-world datasets: most evidence is small synthetic or bundled datasets.
