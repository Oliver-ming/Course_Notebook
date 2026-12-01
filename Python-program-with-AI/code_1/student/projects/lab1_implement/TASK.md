# Practice 1 — Configurable experiments

Start in this folder. The model builders, data loader, fitting and artifact writer already work.
Implement three connected functions in config.py, runner.py and reporting.py. Keep their public signatures.

1. Validate nonempty candidates, unique safe IDs and model parameters without fitting a model.
2. Fit each candidate on training data; evaluate on validation; save it under its ID; append one completion event.
3. Rank using the configured metric at full precision, break exact ties by ID, and save the leaderboard and selection.

Read docs/spec.md and acceptance/test_lab1.py to understand the requirements.
Reuse the supplied training and artifact helpers; do not use test.csv for model selection.

Run the provided tests:
`python -m pytest -q tests acceptance`

Run a real comparison:
`python -m evalboard compare --config configs/compare.json --out runs/practice1`

Review the code changes and inspect the saved models, leaderboard.json, selection.json and events.jsonl.
