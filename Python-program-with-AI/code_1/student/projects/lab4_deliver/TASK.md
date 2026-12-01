# Practice 4 — Deliver batch prediction through two interfaces
Train a small run with the existing compare command first. Then complete a connected feature across:
- prediction.py: predict_csv loads the saved run and creates protected CSV output;
- __main__.py: dispatch_predict forwards CLI input, output and threshold;
- service.py: predict_request validates JSON records and uses the shared predictor.
Do not refit during inference or duplicate prediction rules inside the HTTP handler. Follow docs/spec.md.
Check a normal batch, an invalid request, existing output, and threshold forwarding. Use the supplied browser without redesigning it.
Run `python -m pytest -q acceptance/test_lab4.py tests/test_http.py`, then the full suite.
Start the service, make a real request, inspect the body, and stop it. Update README with the commands you actually ran.
25-minute core: implement all three adapters and verify CLI/HTTP consistency. Last 5 minutes: a partner reruns one command.
Extension/final-project transfer: repeat this workflow on one component of your SuperAgent development code.
