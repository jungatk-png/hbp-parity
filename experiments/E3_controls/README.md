# Matched displacement, norm and cumulative shrinkage

From the repository root, with dependencies from requirements.txt installed:

Run `python E3_controls/run.py`. Uses the E2 prefixes. move adds a random vector of norm 0.5 times the starting norm. reset uses the same vector as the new parameter vector. Only weights change, so this is not a full optimizer restart. gradual applies 2**(-1/100) after each of the next 100 completed nonterminal epochs. Keep and Half duplicate E2 for verification. 990 rows.

See the root README for column definitions and dependencies. Existing outputs in this directory are overwritten when rerunning.
