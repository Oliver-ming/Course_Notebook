# Practice 2 — Testing and debugging

The experiment runner can train models and produce predictions, but a teammate reports two problems:
- Changing held-out feature values changes fitted preprocessing statistics, even when training data are unchanged.
- Batch and single-customer predictions can disagree for the same trained model, and some results are paired with the wrong customer IDs without raising an error.

Investigate and fix the problems in `evalboard/training.py` and `evalboard/prediction.py`. Refer to `docs/spec.md` and `acceptance/test_lab2.py` for the expected behavior. Keep the existing interfaces, supplied data, metric definitions, and valid test expectations unchanged.

Add a regression test with shuffled rows and a nonconsecutive DataFrame index in `tests/test_core.py`.

Verify with:
`python -m pytest -q acceptance/test_lab2.py`
`python -m pytest -q tests acceptance`
