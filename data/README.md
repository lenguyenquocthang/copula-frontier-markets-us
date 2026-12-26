# Data

The price data are **not included** in this repository, because they belong to their providers. To run the code, obtain them yourself from a source whose terms allow it and save them here as `daily_indices_2014_2024.csv`.

| Item | Content |
|---|---|
| Series | Daily closing levels of the S&P 500, VN-Index, S&P MERVAL, CROBEX, MASI and MSM 30, 2014-01-02 to 2024-03-27 |
| Source used in the study | Investing.com |
| Columns | `date,SP500,VNI,MERVAL,CROBEX,MASI,MSM30` |
| Format | Keep only the dates on which all six markets were open (1,686 rows); levels in local currency |

A later download can differ slightly from the data used in the study because providers revise and adjust their series. The published results are in `../reestimation/results/`.
