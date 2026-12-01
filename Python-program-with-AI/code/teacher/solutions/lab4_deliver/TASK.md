# Practice 4 — End-to-end feature delivery

EvalBoard's training code, shared predictor, and local HTTP server are already provided. Complete three functions to make prediction work through both CSV/CLI and HTTP.

- `evalboard/prediction.py`: Implement `predict_csv()` to load a trusted saved run, read a CSV, use `predict_frame()`, and write a new prediction file without overwriting the input or an existing output.
- `evalboard/__main__.py`: Implement `dispatch_predict()` to forward the CLI arguments, including the optional threshold.
- `evalboard/service.py`: Implement `predict_request()` to validate JSON records and options, call `predict_frame()`, and return the run ID and predictions.

Follow `docs/spec.md` and the existing tests. Keep the function signatures unchanged, preserve text IDs and row order, and reuse the provided prediction logic without retraining. Do not modify the tests or data.

Verify with:

```bash
python -m pytest -q acceptance/test_lab4.py tests/test_http.py
python -m pytest -q tests acceptance
```

Then use the commands in `README.md` to save an example model, predict a real CSV, and check valid and invalid JSON requests through the local browser page.
