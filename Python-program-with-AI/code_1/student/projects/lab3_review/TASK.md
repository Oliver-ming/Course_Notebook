# Practice 3 — Review a model-export patch
A proposed change claims to simplify model storage and make the CLI friendlier. Its code is already applied in this checkpoint.
Review evalboard/artifacts.py and evalboard/__main__.py against docs/spec.md.
Check raw-feature prediction after reload, file effects, metadata validation and failure reporting.
Write at least two actionable findings (location, trigger, consequence, test). Give one justified decision on a nonessential suggestion.
Repair the supported defects, preserving the existing API. Keep artifact validation in load_run rather than duplicating it in callers.
Run `python -m pytest -q acceptance/test_lab3.py tests/test_artifacts.py`, then `python -m pytest -q tests acceptance`.
25-minute core: fix artifact completeness and visible failures; complete file-protection checks as part of acceptance.
Extension: extract a validation helper only after behavior is correct; keep the same exceptions and metadata rules.
Never test destructive writes on real input data. Only load artifacts created by your own trusted code.
