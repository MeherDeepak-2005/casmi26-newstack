CASMI spectrum-candidate model v1
Newly trained from random weights; no public model checkpoints bundled.
Use final_model.pt for future inference; see training_result.json for its training scope.
Use best_validation_model.pt only for held-out evaluation.
Diagnostic MRR is not leaderboard MRR: target is guaranteed in a limited candidate set.
Add bundle folder to sys.path, then:
  from inference import Scorer
  scorer = Scorer(bundle_folder)
  scores = scorer.score_candidates(spectra, candidate_smiles)
See inference.py docstring for the spectrum dictionary schema.
Larger scores rank first. Scores are uncalibrated; do not insert at full weight into the 0.464 pipeline without evaluation.
Reproduce with config.json, training source files, pinned input dataset versions and environment.json.
External paths must point to experimental labelled data; source eligibility is the user's responsibility.
