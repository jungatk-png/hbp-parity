# Matched selection and deferral

From the repository root, with dependencies from requirements.txt installed:

Run `python E4_replication/run.py`. pilot.csv crosses 5 ranges, 3 rates and 2 policies on 10 seeds. selected.csv evaluates the winners on 100 new paired seeds. adaptive.csv is a separate 128-unit, rate 0.05, scale 600 comparison on another 100 pairs with lag 200 and minimum relative decrease 0.05.

See the root README for column definitions and dependencies. Existing outputs in this directory are overwritten when rerunning.
