# EvalBoard ML

This is a classroom starter. Task-specific tests may fail until TASK.md is completed. The workflow below describes a completed checkpoint; follow TASK.md for the work in this session.
Run commands from this folder (the one containing evalboard/). Python 3.11+; validated on Python 3.13.5.

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q tests acceptance
python -m evalboard compare --config configs/compare.json --out runs/demo
python -m evalboard predict --run runs/demo/lr_base --input data/new_customers.csv --output out/predictions.csv
python -m evalboard serve --run runs/demo/lr_base
```
Open http://127.0.0.1:8000 in a local browser. Stop with Ctrl+C. Use --port 8001 if needed.
The prediction command uses lr_base as a reproducible example, not necessarily the selected winner.
For the selected candidate, read runs/demo/selection.json and substitute its run_id.
Output paths must be new; choose runs/demo2 or out/predictions2.csv for another run.

A final evaluation is separate: `python -m evalboard evaluate --run runs/demo/lr_base --test data/test.csv`.
Do not select models or tune thresholds using this test result.

## Working with a coding agent
Use the existing authenticated Copilot CLI. Open a disposable lab copy, read TASK.md, and run baseline tests first.
To inspect diffs with Git, initialize once: `git init`, `git add .`, `git commit -m "Lab starter"`.
Configure your local Git identity if Git requests it. No remote repository is required.

## Environment
The runtime dependencies are numpy, pandas, scikit-learn, scipy, joblib and threadpoolctl.
requirements-dev.txt adds pytest and pytest-cov. Install once before class; training and tests need no network or GPU.
The CLI and dashboard use the same fitted model. The server is a local demonstration, not a production host.
Only load model artifacts you created or trust. No model binaries are bundled; create them in this environment.
