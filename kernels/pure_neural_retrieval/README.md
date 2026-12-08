# CPU submission with fast commits

The notebook is self-contained: it embeds `run_mode.py` and `pure_neural_infer.py`.
If either source changes, update its embedded notebook cell before pushing.

Normal Save & Run All performs a cheap preflight (competition schema, checkpoint
presence, inference source syntax) and copies `sample_submission.csv` to
`/kaggle/working/submission.csv`. It does not load models, retrieve candidates,
install RDKit, or solve the visible molecules. This does not test every model or
dependency; a tiny local CPU integration check with the real checkpoints was
also run when introducing this path.

Kaggle's scoring rerun executes the full three-model retrieval pipeline. Detection
uses the platform scoring flag, with the known visible spectrum signature as a
fallback if the flag is absent. A changed spectrum signature always enables
inference; there is no molecule-count cutoff. `RUN_VISIBLE_SMOKE = True` opts
into running the full visible dataset explicitly.

The accelerator is CPU (`enable_gpu: false`, empty `machine_shape`). CPU execution
uses at most four PyTorch threads and four feature workers, smaller molecule and
graph batches, and the original candidate limits and model blend. Full hidden-test
runtime has not been benchmarked; the competition limit is nine hours. P100 is
retired and Kaggle CLI 2.2.5 reports that P100 requests run on T4 instead.

An empty *scored* CSV is rejected by the competition. The commit artifact uses the
provided sample file; the scoring rerun replaces it with actual predictions.

```sh
/Users/meher/anaconda3/envs/ml/bin/kaggle kernels push -p kernels/pure_neural_retrieval
/Users/meher/anaconda3/envs/ml/bin/kaggle kernels status meherdeepak2005/casmi26-pure-neural-retrieval/VERSION
/Users/meher/anaconda3/envs/ml/bin/kaggle competitions submit enveda-CASMI26-molecule-id-mass-spectra -k meherdeepak2005/casmi26-pure-neural-retrieval -v VERSION -f submission.csv -m "CPU, fast commit; full inference on scoring rerun"
```

Submit only after the saved version is COMPLETE. `kernels push --no-run` does not
produce an output file and is not a substitute for the fast commit.

## Verified deployment (2026-12-07)

- Version 4: COMPLETE on Kaggle, GPU disabled, remote machine shape `None`.
- Run log: fast preflight at 20.30s; last notebook stage at 20.38s;
  notebook export finished around 30.33s (including platform startup/export).
- Audit: `mode=fast-commit`, `scoring=false`, `run_inference=false`.
- Commit output: byte-identical to the provided 400-row sample submission.
- Submitted Version 4 using the CLI command above with `-v 4`.
- Submission reference: `59486792`; accepted, PENDING when last checked.
- Three submissions remained that day after this submission.
- Full hidden-test CPU runtime and public score remain unverified.
