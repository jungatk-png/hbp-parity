# E8: three training policies on full parity tables

From this directory with Python 3.11 and requirements.txt run:
    python run.py 8
    python run.py 10
    python analyze.py

For a clean run copy only *.py and requirements.txt. Existing pilot and test CSVs are resumed. 10pilot.csv reuses BP rows from E7_30k and 10test.csv reuses A and C from E7_fixed/test.csv. B was run on the matching seeds. The 8-bit runs were generated for E8. Some E7 capped pilot rows lack terminal diagnostics. Ranking uses only epochs and success.

A: BP R=0.3, tune LR. B: BP tune R and LR. C: HBP fixed R=600, LR=0.7, historical 8-bit schedule unchanged for both sizes. R scales the random initialization, including biases. Momentum 0.8. See run.py train for the rescaling schedule. Full lexicographic patterns, 16 hidden units. Maximum 30000 epochs.

Pilot: 10 seeds 46000-46009 per pair, R=0.3,1,3,10,600 and LR=0.1,0.3,0.7. A uses a subset of B. Maximize online hits below 0.1, then minimize capped mean, R, LR. Test: seeds 48000-48099, frozen total half squared error <0.1 at epoch end. Misses cost 30000. The 10000 column is an intermediate checkpoint. Each seed shares the random draws across arms within size. This is a retrospective comparison with previously observed settings, not a blind transfer test. No unseen input patterns.

paired.csv: exact two-sided McNemar on success, unadjusted. Mean difference in capped epochs (first minus second) with percentile interval from 10000 paired bootstrap samples. The contrasts do not isolate hopping from initialization and learning rate.
Supplement: python control.py 8 runs BP R=3 LR=0.1 with matched seeds to isolate the range change from A. Compare 8control.csv to A in 8test.csv. For 10 bits B already matches this setting.
