# figures/

One script per figure or table of the paper, drawn from the recorded data in `../data/` (four of them also
simulate), the TikZ sources of the three diagrams, and `make_figures.sh`, which builds everything:

```bash
figures/make_figures.sh                                                  # from data/ into output/
CF_DATA=results/data CF_OUT=results/figures figures/make_figures.sh      # from a folder written by simulation/collect.py
```

The diagrams need `latexmk` with pdfLaTeX, and PyMuPDF for cropping. Each script can also be run alone, e.g.
`python figures/fig3.py`; `CF_DATA` and `CF_OUT` work the same way.

| Item | Made by | From |
|---|---|---|
| Figs. 1 and 2, Extended Data Fig. 1 | `tikz/build.sh` | TikZ sources in `tikz/` |
| Fig. 3a, b | `fig3.py` | `hit_counts.csv` |
| Fig. 3c | `fig3.py` | `rerun_success.csv`, sets `revision` and `revision_null_N0_1000` (null model) |
| Fig. 4; the between-run test quoted in the Results (`fig4_dispersion.txt`) | `fig4.py` | `path_fresh.csv`, `path_restarts.csv` |
| Extended Data Fig. 2 | `ed_fig2.py` | `rerun_success.csv`, sets `revision` and `revision_null_N0_1000` (null model) |
| Extended Data Fig. 3 | `ed_fig3.py` | simulated when run |
| Extended Data Fig. 4 | `ed_fig5.py` | simulated when run (about 4 minutes on 10 cores) |
| Extended Data Fig. 5 | `size_test.py` | `size_test.csv`, `hit_counts.csv` (null model at N0 = 100 and 1000; energy-graded start-size runs; k = 1 for panel c), `popsize_test.csv` |
| Extended Data Fig. 6 | `ed_fig7.py` | `block0_hits.csv`, `size_test.csv` (null-model hit count); simulated when run (under a minute on 10 cores) |
| Extended Data Fig. 7, and the numbers quoted with it (`ed_persistence.txt`) | `ed_persistence.py` | `persistence.csv`, `persistence_exchange.csv` |
| Extended Data Tables 3 and 4; the values of Fig. 3a and b; hit rates by curve steepness | `tables.py` | `order_test.csv`, `test_counts.csv`, `hit_counts.csv`, `rerun_success.csv` |
| Population sizes at scale k (Extended Data Fig. 5c legend, Results) | `scale_sizes.py` | simulated when run (about half an hour; not in `make_figures.sh`) |
| | `common.py` | Shared: data and output folders, colours, the null-model baseline N0, percentages with Wilson intervals, McNemar test, population size from event counts |

Script names follow the figure numbers of an earlier draft (`ed_fig5.py` draws Extended Data Fig. 4, `ed_fig7.py`
Extended Data Fig. 6); the table above is the current numbering.

Output goes to `output/` (or `CF_OUT`): one PDF per figure (`ed_fig2.png` for Extended Data Fig. 2), `tables.txt`,
`size_test.txt`, `fig4_dispersion.txt`, `ed_persistence.txt`, `scale_sizes.txt`, and `.npz` files with the simulated values of the figures that simulate. Inside
the paper's repository, and with neither `CF_DATA` nor `CF_OUT` set, `ed_fig2.py` also refreshes the paper's copy in
`../figures/Used/`.