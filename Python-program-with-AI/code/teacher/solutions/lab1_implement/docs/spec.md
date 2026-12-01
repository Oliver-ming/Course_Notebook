# EvalBoard ML behavior
## Inputs and experiments
CSV schema is sample_id plus six declared features; labelled splits also include binary label.
IDs are unique, nonempty strings. Text IDs such as NA and 001 must stay literal.
Numeric blanks are missing, infinity is invalid. Missing numeric values are imputed from training data.
Categorical blanks use training-fitted imputation. Unknown inference categories are allowed.
Train/validation IDs cannot overlap. Config paths resolve relative to the JSON config, not the shell directory.
Each candidate must have a unique path-safe ID; accepted models are logreg, tree and forest.
Fit a fresh complete pipeline per candidate, on train only. Select using validation accuracy or macro_f1.
Macro-F1 averages over fixed classes [0,1] with zero_division=0. Rank at full precision, break exact ties by ID.
No test path belongs in the experiment comparison config. Final evaluation uses a frozen saved pipeline and disjoint test IDs.
## Artifacts
A completed candidate has model.joblib, manifest.json and validation_predictions.csv.
Save the complete fitted preprocessing + model pipeline, feature schema, config, seed, data hashes and package versions.
Model artifacts are trusted local files only. Checksums are provenance, not a sandbox for untrusted pickle/joblib.
Refuse existing output directories. Remove only a new incomplete directory owned by the current failing operation.
A comparison writes leaderboard.json, selection.json and candidate-completion events.jsonl after running candidates.
## Prediction and interfaces
Prediction must not fit or mutate the pipeline. Preserve input IDs and row order regardless of DataFrame index.
Output: sample_id, prediction and probability (P(label=1)). Default decision uses pipeline.predict.
An explicit threshold in [0,1] uses probability >= threshold. Validate its type and finiteness.
CSV output cannot equal input and cannot overwrite an existing file. Core functions raise errors; CLI reports stderr and returns 2.
POST /predict accepts records and optional threshold. Each record has ID and all six feature fields.
Return 200 and run_id/predictions on success, 400 for invalid input, 404 for unknown routes, 500 for unexpected failures.
The server loads a trusted model at startup; restart to change it. Bind only to 127.0.0.1.
