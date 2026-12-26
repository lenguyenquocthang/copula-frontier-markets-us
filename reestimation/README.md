# Reproducing the results

```bash
pip install -r requirements.txt
python run.py            # reads ../data/daily_indices_2014_2024.csv, writes results/ (about 17 minutes on two cores)
python make_figures.py   # writes results/figures/
```

| File | Content |
|---|---|
| `run.py` | Data checks, descriptive statistics, AR–GJR-GARCH selection, 17 copula families by period, bootstrap intervals, tests of fit, symmetry and stability, joint-extreme counts, lagged dependence, out-of-sample log scores |
| `make_figures.py` | Dependence, joint falls and period comparison |
| `results/results.json` | Every number used in the report and the presentation |
| `results/standardised_residuals.csv` | Standardised residuals of the six marginal models |

Random draws use fixed seeds. The loader stops if index levels are missing or non-positive, or if dates are duplicated or out of order. Out-of-sample filters, copula parameters and residual distributions use only data before each forecast block.
