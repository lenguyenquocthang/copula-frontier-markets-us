# Dependence Between Five Frontier Stock Markets and the S&P 500

GJR-GARCH–copula models for **Vietnam, Argentina, Croatia, Morocco and Oman**, 1,686 common trading sessions from January 2014 to March 2024. Group study; part of my [quant portfolio](https://github.com/lenguyenquocthang/quant-portfolio).

**Pages:** [Landing](https://lenguyenquocthang.github.io/copula-frontier-markets-us/) · [Scroll presentation](https://lenguyenquocthang.github.io/copula-frontier-markets-us/presentation/) · [Research report](https://lenguyenquocthang.github.io/copula-frontier-markets-us/report/)

## Method

$$\sigma_t^2=\omega+\sum_i\alpha_i\varepsilon_{t-i}^2+\gamma\,\varepsilon_{t-1}^2\mathbb 1_{\{\varepsilon_{t-1}<0\}}+\sum_j\beta_j\sigma_{t-j}^2,\qquad \hat\theta=\arg\max_\theta\sum_t\ln c(\hat u_t,\hat v_t;\theta),\qquad \lambda_L=\lim_{q\to0^+}\frac{C(q,q)}{q}$$

Each index is filtered with an AR–GJR-GARCH model chosen by AIC. Seventeen copula families are fitted to the ranks of the standardised residuals. Confidence intervals come from 1,000 bootstrap samples; goodness of fit, radial symmetry and stability across periods are tested; copula forecasts are scored on 706 out-of-sample sessions.

## Main findings

| Item | Result |
|---|---|
| Strength of dependence (Kendall's τ) | MERVAL 0.25, CROBEX 0.10, VN-Index 0.08, MASI 0.06, MSM30 0.04; no 95% interval contains 0 |
| Copula selection | Student-t has the lowest AIC in four markets and is not rejected in any (p = 0.15 – 0.81); the Gaussian and Rot-BB7 are rejected at 5% for the VN-Index and MERVAL |
| Joint sharp falls (both series in their lowest 5%) | 7 to 21 sessions against 4.2 under independence; significant in all markets except MSM30 |
| Tail asymmetry | Not established: the symmetry test gives p ≥ 0.12 in every market and period |
| COVID-19 | Point estimates rise in four markets, but no change in τ is significant and one copula for all periods is not rejected (p ≥ 0.35) |
| Time zones | The VN-Index depends more on the previous S&P 500 session (τ = 0.11) than on the same-day session (0.08) |
| Out of sample | Student-t improves on independence at 5% for the VN-Index, MERVAL and CROBEX, not for MASI and MSM30 |

## Limitations

Only days on which all six markets trade (Monday to Thursday); returns in local currency; closing prices are not synchronous; few joint extremes per period, so tests of symmetry and stability have low power.

## Repository

| Path | Content |
|---|---|
| `presentation/` | Scroll presentation (VI/EN, light/dark) |
| `report/` | Research report (VI/EN) |
| `data/` | How to obtain the data (files not included) |
| `reestimation/` | Python code, results (JSON), standardised residuals and figure |
| `SUMMARY.md` | One-page summary |

Save the data file in `data/` first (see `data/README.md`), then:

```bash
cd reestimation && pip install -r requirements.txt
python run.py
python make_figures.py
```

The MIT licence covers the code and text only. Price data belong to their providers and are not included; see `data/README.md`.

Academic analysis, not investment advice.
