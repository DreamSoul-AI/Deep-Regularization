# Reference environment for reviewing the current package

The package's broad library requirements are declared in
[pyproject.toml](../../pyproject.toml). Its `test` extra declares pytest.
This folder separately records the **observed Windows reference environment**
used for local software validation, so the versioned code can be reviewed without
guessing which globally installed dependencies were present.

| Component | Observed version |
|---|---|
| Python | CPython 3.10.7, AMD64 |
| NumPy / SciPy | 2.2.6 / 1.15.3 |
| PyTorch | 2.5.1+cu121 |
| CUDA runtime / cuDNN | 12.1 / 90100 |
| pytest | 9.0.3 |
| Build tools | setuptools 63.2.0, wheel 0.46.3 |
| Local GPU / driver | RTX 3060 Ti / 610.88 |

[reference_environment.json](reference_environment.json) is the machine-readable
observation. [requirements-reference.txt](requirements-reference.txt) pins the
installed transitive runtime, test, and build dependencies for the recorded
Windows/Python environment; unrelated global packages are excluded. The current
`.venv-deep-regularization` inherits system packages. The instructions below use
a new isolated environment instead and do not alter the system installation.

## Recreate the reference package set

Use a Python 3.10.7 interpreter for the closest reproduction of this reference.
From the repository root, with that interpreter available as `python`:

```powershell
python -m venv .venv-clean-review
& '.\.venv-clean-review\Scripts\python.exe' -m pip install --no-deps --index-url https://download.pytorch.org/whl/cu121 torch==2.5.1+cu121
& '.\.venv-clean-review\Scripts\python.exe' -m pip install -r environments/deep_regularization/requirements-reference.txt
& '.\.venv-clean-review\Scripts\python.exe' -m pip install . --no-deps --no-build-isolation
& '.\.venv-clean-review\Scripts\python.exe' -m pip check
```

The Torch wheel comes from the PyTorch CUDA 12.1 index; the remaining packages
use the configured Python package index. These are reconstruction instructions,
not a claim that this cleanup downloaded and reinstalled the pinned environment.
Internet/package-cache access is needed if the wheels are not already available.
The recorded pins describe the validated environment; they are not a recommendation
to downgrade another project's interpreter or dependencies.

The observed setuptools 63.2.0 supports the normal wheel build used above but
does not expose the PEP 660 `build_editable` hook. This repository has no legacy
`setup.py`, so do not add `-e` to the pinned-environment installation command.
The test configuration explicitly imports the current checkout's `src/` tree;
the installed command-line package should be reinstalled after source changes.

For another operating system or a CPU-only Torch build, use an appropriate
environment and validate it independently. Changing Torch builds, drivers, or
dependency versions does not preserve the identity of an existing training run.
The package deliberately does not promise CPU/CUDA or cross-version exact resume.

## Verify the checkout

```powershell
& '.\.venv-clean-review\Scripts\python.exe' -m deep_regularization validate configs/deep_regularization/admm_square.example.json
& '.\.venv-clean-review\Scripts\python.exe' -m pytest tests/deep_regularization -q -p no:cacheprovider
```

Configuration validation does not require input data or start training. The tests
use small temporary software inputs, including short training loops to verify
implementation behavior; their scores are not research results. CUDA-specific
tests skip when CUDA or the required free memory is unavailable. Report skips
explicitly; a CPU-only pass is not evidence that CUDA tests ran.

The [frozen reference bundle](../../tests/fixtures/deep_regularization/README.md)
is part of the checkout. It supplies the exact eight historical source files
needed for equivalence tests, with SHA256 verification. No historical result
directory, external repository, dataset, pretrained model, or Optuna installation
is required for this package's test suite.

The runtime package lives in `src/deep_regularization/`. The large legacy scripts
and frozen scientific results remain separate and have their own environment and
provenance rules. See the [migration scope](../../docs/reports/CODE_MIGRATION_20261026.md).

## Authorized local A1/B1 study

On October 28 the user switched the approved A1/B1 study from unavailable AutoDL
capacity to this Windows workstation. The existing
`.venv-deep-regularization/Scripts/python.exe` provides Python3.10.7 and the
required pinned runtime through its recorded system/user package paths. In this
checkout, Torch2.5.1+cu121 is in the Python user site; disabling that site exposes
a different global Torch installation. Preserve the same import policy in
preflight, preparation and controller subprocesses; do not modify either installed
package set. The current method uses the RTX3060Ti; original
LassoNet0.0.20 uses CPU under strict determinism. See the
[protocol](../../docs/plans/PLAN_20261028_PARAMETER_LASSONET_V1.md) for the unchanged
264-job budget, exact inputs, readouts and first-failure stop rule.

From the repository root, run local preflight once in a fresh evidence directory:

```powershell
Remove-Item Env:PYTHONNOUSERSITE -ErrorAction SilentlyContinue
& '.\.venv-deep-regularization\Scripts\python.exe' -B experiments/deep_regularization/preflight.py --execution-target local --output .runtime/local_study_20261028/preflight_v2/software_verification.json
```

Only a current `passed` record with both suites passing and zero skipped tests
permits preparation. Preserve failed software evidence and use a new evidence
directory after a reviewed repair. Do not edit a verification record.

```powershell
& '.\.venv-deep-regularization\Scripts\python.exe' -B experiments/deep_regularization/study.py prepare --execution-target local --root results/studies/parameter_lassonet_20261028_v1 --verification .runtime/local_study_20261028/preflight_v2/software_verification.json
```

Preparation does not train. It creates the immutable source/input snapshot,
actual local environment identity and 264 resolved jobs. Review its `study.json`
and `freeze.json`, then launch only the snapshot's `study.py run` with the recorded
freeze SHA256. One controller owns one worker at a time. A local run has no
AutoDL lease or paid-runtime timer and never shuts down the operating system.
The controller requests system wakefulness while active without changing the
display or global power settings, then releases that request on exit.

Follow `run_status.json`, `controller.log`, per-job status and provisional
`SUMMARY.md`. Do not repeat the launch, delete locks, retry a failed job or resume
an interrupted study automatically. On Windows, forcibly ending the controller
can leave its worker alive: inspect and stop the recorded child as well before
any further action. Only a verified `completion.json` establishes all-job success.
