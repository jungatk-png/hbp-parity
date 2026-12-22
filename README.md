# Big Hopping — parity experiments

**Tae-Kyoung Kim** · Independent Researcher, Republic of Korea

Code and data for *Big Hopping: A Learning Strategy for Exploring Multiple Solutions in Neural Networks*. Hopping Backpropagation (HBP) periodically contracts the weights and biases of a sigmoid network while retaining momentum. The original method was developed in 1997 and documented in the author’s 1998 master’s thesis at Pusan National University.

## Main comparison

Each row uses 100 paired seeds, 16 hidden units, the complete parity table and a 30,000-epoch cap. A hit requires fixed-weight total half-squared error below 0.1.

| Inputs | BP, range 0.3 | BP, selected range and rate | HBP, range 600 and rate 0.7 |
|---|---:|---:|---:|
| 8 | 0 | 92 | 97 |
| 10 | 0 | 72 | 90 |

The results concern optimization on the training table. The shared-state experiments use different stopping rules. See the [E8 protocol](experiments/E8_three/README.md), [summary](experiments/E8_three/summary.csv) and [supporting experiments](experiments/README.md).

## Reproduction

The experiments directory contains the original experiment groups used by the article and supplement, with locally generated parity data. Python 3.11.9 on Windows was used for the study. Install dependencies from experiments/requirements.txt. Use a fresh working copy when rerunning experiments. Raw records and summaries are included. 

## Main article
Tables 1–5 and Figures 4–6 use experiments/E8_three. Its README describes selection, the common-rate control, reused records, and fresh runs. For a clean rerun use a separate folder containing only that group's Python files and requirements. To recompute the summary from included runs, execute python analyze.py inside E8_three. Table 5 uses paired differences, not a difference between two unpaired success-only means. Figure 1 uses the E1 trace from Supplementary Figure S1. Figures 2 and 3 are conceptual diagrams.

Tables 6–8 and Figures 7–8 use E2_scale and E3_controls. Run python check.py from experiments to recreate E2_199_by_seed.csv. Count rows by keep_F_pass and the number of successful contractions (0, 1, or at least 2). The column third means retain one third. See experiments/README.md for the other drivers. The full repeated training runs are not needed for manuscript compilation.

## Supplement
S1–S7 use experiments/E1_factorial through E5_frozen and the archived summary and paired tables. Supplement S4 describes main Figure 8. The E1 and E2–E4 online endpoints differ from the main E8 endpoint. Do not pool the seed blocks.


## Figures
Run python figures.py in this directory with the listed requirements and Windows fonts. Figures 2 and 3 are conceptual, not measurements. Figure 6 uses the paired counts tabulated in Table 4. Other curves are rendered from recorded series. OpenAI Codex assisted with the experimental code, analyses, and figure scripts. No new trials are needed to compile the paper.

## Licensing

Tae-Kyoung Kim licenses the source code under the [MIT License](LICENSE-MIT.txt).
The data and documentation are licensed under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).
When reusing data or documentation, credit Tae-Kyoung Kim, link to the [repository](https://github.com/jungatk-png/hbp-parity) and license, and indicate any changes.
