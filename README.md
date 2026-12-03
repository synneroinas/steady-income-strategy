# Steady Income Strategy – interactive backtest

Streamlit app for the 2270 Financial Modeling group assignment (Group_BI).

The strategy splits a retiree's portfolio each month between high-dividend US stocks (VYM) and short-term US
Treasuries (SHV). The stock share is

    stock share = min( cap , target volatility ÷ volatility of VYM over the last N trading days )

decided with prices up to the last trading day of the previous month and traded at that day's close; trading costs
are charged on the value bought and sold. It is compared with a static mix of the same funds (stock share = target
volatility ÷ the S&P 500's volatility 1993–2007, 29.6% in the base case), the S&P 500 (SPY), VTINX and SHV.

## What the user can change
- target volatility, volatility window and maximum stock share
- a signal one month older (robustness check)
- trading cost
- withdrawal rate, retirement length and number of simulations

## What the app shows
- value of 1 USD invested since January 2008 (log scale)
- annualized return, volatility, Sharpe ratio, maximum drawdown, and beta, alpha (with t-statistic) and
  information ratio against the static mix and the S&P 500
- stock share over time, turnover and trading costs, drawdowns against the 10% loss limit
- historical withdrawals 2008–2025 and the share of simulated retirements in which the money lasts
  (block bootstrap of 12-month blocks of real monthly returns)

The calculations in `strategy.py` are taken from our notebook (`Group_BI_Financial_Modeling.ipynb`, Sections 2–4, 6, 9
and 10), including the Monte Carlo seed, so with the default settings the app shows the same numbers as the
notebook and the prospectus.

## Data
Yahoo Finance via `yfinance` (VYM, SHV, SPY, VTINX, adjusted for splits and dividends, January 1993 – December 2025)
and FRED (`TB3MS`, `CPIAUCSL`). Data are downloaded when the app starts and cached for 24 hours.

## Files
| File | Content |
|---|---|
| `app.py` | Streamlit user interface |
| `strategy.py` | Data download, allocation rule, backtest, performance measures, withdrawals, simulation |
| `requirements.txt` | Python packages |

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

*Backtested results are not a reliable indicator of future results.*
