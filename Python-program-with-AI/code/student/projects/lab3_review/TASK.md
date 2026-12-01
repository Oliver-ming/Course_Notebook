# Practice 3 — Code review and repair

A teammate has changed parts of EvalBoard. The proposed changes are already in the provided code, but they have not yet been accepted.

Review `evalboard/artifacts.py` and `evalboard/__main__.py` against `docs/spec.md` and the existing tests. Identify possible problems and verify at least two concerns using the code or tests. Fix confirmed problems while keeping the required behavior and existing interfaces unchanged. Consider optional improvements only if they are useful and justified.

Keep the provided tests and data unchanged. Use temporary directories when checking file writes or cleanup, and only load model files you trust.

Verify with:

```bash
python -m pytest -q acceptance/test_lab3.py tests/test_artifacts.py
python -m pytest -q tests acceptance
```
