# Steady Income Strategy – interactive backtest

Streamlit app for the 2270 Financial Modeling group assignment (Group_BI).

The strategy splits a retiree's portfolio each month between high-dividend US stocks (VYM) and short-term US
Treasuries (SHV). The stock share is

    stock share = min( cap , target volatility ÷ volatility of VYM over the last N trading days )

decided with prices up to the last trading day of the previous month and traded at that day's close; trading costs
are charged on the value bought and sold. It is compared with a static mix of the same funds (stock share = target
volatility ÷ the S&P 500's volatility 1993–2007, 29.6% in the base case), the S&P 500 (SPY), VTINX and SHV.

## What the user can change
- **Your plan:** savings, yearly withdrawal, how many years the money must last, and the largest fall the investor
  can accept (this sets the risk target: target volatility = half the accepted fall)
- **Adviser settings:** volatility window, maximum stock share, trading cost, a signal one month older, number of
  simulations

## What the app shows
1. Monthly income in dollars
2. What to expect: the share of simulated retirements in which the money lasts, and the largest fall since 2008 in
   dollars, each checked against the investor's standard and loss limit
3. The savings path of a retiree who started in January 2008, through the financial crisis, COVID-19 and 2022
4. A comparison with a fixed mix of the same funds, a Vanguard retirement fund (VTINX), the S&P 500 and Treasuries
5. How the rule works, with the stock share each month
6. For advisers: value of 1 USD invested (start = 1), annualized return, volatility, Sharpe ratio, beta, alpha with
   t-statistic, information ratio and maximum drawdown against the fixed mix and the S&P 500, and all assumptions

The calculations in `strategy.py` are taken from our notebook (`Group_BI_Financial_Modeling.ipynb`, Sections 2–4, 6,
9 and 10), including the Monte Carlo seed, so with the default settings the app shows the same numbers as the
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
| `.streamlit/config.toml` | Colours and light theme |

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

*Backtested results are not a reliable indicator of future results.*
