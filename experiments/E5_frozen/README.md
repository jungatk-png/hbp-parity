# Stopping sensitivity

From the repository root, with dependencies from requirements.txt installed:

Run `python E5_frozen/run.py` after E4. This post hoc check fixes the observed E4 winners (BP R=3, eta=.3 and HBP R=10, eta=.7). Same 100 seed pairs as selected.csv. Check a frozen scalar loss after each epoch, stopping the evaluation early if the partial sum reaches 0.1. Cross-check the hit indicator with the matrix evaluation. No retuning.

See the root README for column definitions and dependencies. Existing outputs in this directory are overwritten when rerunning.
