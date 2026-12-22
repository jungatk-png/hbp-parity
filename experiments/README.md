# Big Hopping in Neural Network Training

Experiment groups E1–E5 and E8 for Big Hopping. Use the E8_three README for the main comparison. Run the following commands inside experiments for E1–E5.

## Reproduce

Tested in Windows with CPython 3.11.9. Create a clean virtual environment and run from this directory. Parity data are generated locally. Use a copy of this repository if you want to preserve all supplied results, since scripts replace their own output files. For a quick check with the included results, run only the last three commands.

```text
python -m pip install -r requirements.txt
python E1_factorial/run.py
python E2_scale/run.py
python E3_controls/run.py
python E4_replication/run.py
python E5_frozen/run.py
python stats.py
python validate.py
python check.py
```

See the root guide for figure generation.

- E1 tests the 2 by 2 factorial. E2 varies retained weight at two prefixes. E3 compares directions and timing. E4 separates parameter selection, evaluation and the adaptive check. E5 was added after noticing differences between online stopping and frozen evaluation.
- stats.py groups by experiment, fork and arm. Intervals on individual proportions use Wilson scores. Cost intervals are percentile bootstrap limits over pairs with seed 970, 10,000 resamples. Exact two-sided McNemar tests use only discordant pairs. No multiplicity correction. validate.py checks reference trajectories, matched random control constraints, row counts and shared branches. Small platform-specific numerical deviations may alter exact trajectories.

## Data dictionary

- seed, arm, start and epochs: paired seed, branch, prefix length and total epochs including the prefix. Failures are capped at 10000. Inputs are deterministic and shared. Do not pool rows over arms, forks or seed blocks as independent samples.
- online accumulates half squared errors before sample updates. success is online <0.1 except E5, where success is determined by frozen evaluation. frozen is the returned model's half squared error sum. verified is frozen <0.1. correct is the count at cutoff 0.5, perfect in summaries counts 256/256 runs.
- hops and skips count scheduled decisions within the recorded continuation, excluding the prefix and the single fork intervention. The branch label gives that intervention. pre/post and pre_acc/post_acc refer to frozen loss and number correct at the fork. prior is the last prefix online score. after100 is the online score after 100 additional epochs or at earlier stopping. norm, norm_ratio, step_ratio describe the pre-norm, post/pre and displacement/pre. up counts immediate frozen loss increases.
- In paired.csv gains and losses count exclusive successes for arm and ref respectively. earlier/later compare capped end epochs. mean_delta is arm minus ref, with lo/hi bootstrap bounds. E4 pilot is not pooled in the summary.
- Seed sets and the original hyperparameters were selected for this parity study. Results are conditional on the cap, input order, sigmoid arithmetic and output-first update. The included scripts contain no MNIST evaluation.

## Publication notes

Original method: T.-K. Kim, Pusan National University master's thesis, 1998 (approved 1997). See ../references.txt for source links.
