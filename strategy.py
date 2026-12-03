"""Steady Income Strategy (Group_BI) – calculations for the Streamlit app.

The functions are taken from our notebook (Group_BI_Financial_Modeling.ipynb), Sections 2-4, 6, 9 and 10,
so that the app gives the same numbers as the notebook and the prospectus for the same settings.
"""
import numpy as np
import pandas as pd

# --- sample and assets (notebook Section 1) -----------------------------------------------------
START_DATA     = '1993-01-01'   # pre-sample data for the benchmark weight
PRE_SAMPLE_END = '2007-12-31'
BT_START       = '2008-01-01'
BT_END         = '2025-12-31'
DOWNLOAD_END   = '2026-01-01'   # yfinance excludes the end date
EQ, BILL, MKT, PEER = 'VYM', 'SHV', 'SPY', 'VTINX'

# --- base-case rule and tests ---------------------------------------------------------------------
TARGET_VOL, VOL_WINDOW, W_MAX, COST = 0.05, 126, 0.60, 0.001
W0, MC_YEARS, N_SIM, BLOCK, SEED = 1_000_000, 30, 10_000, 12, 2270


# --- data (notebook Section 2) --------------------------------------------------------------------
def download_prices():
    import yfinance as yf
    data = yf.download([EQ, BILL, MKT, PEER], start=START_DATA, end=DOWNLOAD_END,
                       interval='1d', auto_adjust=True, progress=False)
    prices = data['Close'].copy()
    if getattr(prices.index, 'tz', None) is not None:
        prices = prices.tz_localize(None)
    return prices


def fred_series(code):
    url = ('https://fred.stlouisfed.org/graph/fredgraph.csv?id=' + code + '&cosd=2006-01-01&coed=' + BT_END)
    s = pd.read_csv(url, index_col=0, parse_dates=True, na_values='.').iloc[:, 0]
    s.index = s.index + pd.offsets.MonthEnd(0)
    return s


def prepare(prices, tb3ms, cpi):
    """Daily log returns, monthly simple returns, risk-free rate and inflation, as in the notebook."""
    daily_log = np.log(prices).diff(1)
    monthly_prices = prices.resample('ME').last()
    monthly_ret = (monthly_prices / monthly_prices.shift(1) - 1).loc[BT_START:BT_END]
    months = monthly_ret.index
    rf = (tb3ms / 100 / 12).shift(1).reindex(months).ffill()          # T-bill rate of the previous month
    all_months = pd.date_range('2006-01-31', BT_END, freq='ME')
    cpi = cpi.reindex(all_months).interpolate().ffill()
    infl = (cpi / cpi.shift(1) - 1).reindex(months)
    vol_pre = daily_log[MKT].loc[:PRE_SAMPLE_END].std() * np.sqrt(252)  # S&P 500 volatility 1993-2007
    return dict(daily_log=daily_log, monthly_ret=monthly_ret, months=months, rf=rf, rf_log=np.log(1 + rf),
                infl=infl, vol_pre=vol_pre)


# --- rule and backtest (notebook Sections 3-4) ----------------------------------------------------
def target_weights(d, target, window, w_max, lag=1, eq=EQ):
    """Stock share for each month of the backtest, decided `lag` months earlier (lag=1: end of previous month)."""
    vol = d['daily_log'][eq].rolling(window=window).std() * np.sqrt(252)
    w = (target / vol.resample('ME').last()).clip(upper=w_max)
    return w.shift(lag).loc[BT_START:BT_END]


def run_backtest(d, w, cost, eq=EQ):
    """Monthly gross and net returns of a stock/Treasury portfolio with stock share w.
    Turnover = 2 x |new share - drifted share|; the first month buys the whole portfolio (turnover 1)."""
    r = d['monthly_ret']
    out = pd.DataFrame(index=d['months'])
    out['w_eq'] = w
    out['gross'] = out['w_eq'] * r[eq] + (1 - out['w_eq']) * r[BILL]
    out['w_end'] = out['w_eq'] * (1 + r[eq]) / (1 + out['gross'])
    out['turnover'] = 2 * (out['w_eq'] - out['w_end'].shift(1)).abs()
    out.loc[out.index[0], 'turnover'] = 1.0
    out['cost'] = cost * out['turnover']
    out['net'] = out['gross'] - out['cost']
    return out


def static_share(d, target, w_max):
    """Fixed stock share of the benchmark, set without hindsight: target / S&P 500 volatility 1993-2007."""
    return min(w_max, target / d['vol_pre'])


# --- measures (notebook Section 6), on monthly log returns ------------------------------------------
def alpha_t(r, bench, rf_log):
    df = pd.concat([r - rf_log, bench - rf_log], axis=1).dropna()
    y, x = df.iloc[:, 0].values, df.iloc[:, 1].values
    X = np.column_stack([np.ones_like(x), x])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ coef
    s2 = e @ e / (len(y) - 2)
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    return coef[0] / se[0] if se[0] > 0 else np.nan


def performance(r, bench, rf_log):
    """r, bench: monthly log returns."""
    ex, bex = r - rf_log, bench - rf_log
    active = r - bench
    beta = ex.cov(bex) / bex.var()
    alpha = 12 * (ex.mean() - beta * bex.mean())
    path = r.cumsum().apply(np.exp)
    hwm = np.maximum(path.cummax(), 1.0)
    dd = (hwm - path) / hwm
    return pd.Series({
        'Annualized average return': 12 * r.mean(),
        'Annualized volatility': np.sqrt(12) * r.std(),
        'Sharpe ratio': (12 * ex.mean()) / (np.sqrt(12) * ex.std()),
        'Beta': beta,
        'Alpha (annualized)': alpha,
        't-statistic of alpha': alpha_t(r, bench, rf_log),
        'Information ratio': (12 * active.mean()) / (np.sqrt(12) * active.std()) if active.std() > 0 else np.nan,
        'Maximum drawdown': dd.max()})


def sharpe_se(sr, n_years):
    """Standard error of the Sharpe ratio (Lo, 2002)."""
    return np.sqrt((1 + 0.5 * sr ** 2) / n_years)


# --- withdrawals (notebook Sections 9 and 10) ---------------------------------------------------------
def history_path(r_simple, infl, rate, w0=W0):
    """Actual path 2008-2025: each month withdraw (raised with inflation), then earn the month's return."""
    wd = w0 * rate / 12 * (1 + infl).cumprod()
    wealth, path = w0, []
    for t in r_simple.index:
        wealth = max(wealth - wd[t], 0) * (1 + r_simple[t])
        path.append(wealth)
    return pd.Series(path, index=r_simple.index), float(wd.sum())


def block_indices(t_hist, years=MC_YEARS, n_sim=N_SIM, block=BLOCK, seed=SEED):
    """Indices of resampled 12-month blocks, with the notebook's seed (same draws as the notebook)."""
    np.random.seed(seed)
    n_months = years * 12
    n_blocks = n_months // block
    starts = np.random.randint(0, t_hist - block + 1, size=(n_sim, n_blocks))
    return (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_sim, n_blocks * block)


def simulate(r, wd_rate):
    """Savings start at 1; each month withdraw wd_rate/12, then earn the month's real return."""
    wd = wd_rate / 12
    wealth = np.ones(r.shape[0])
    path = np.zeros(r.shape)
    for t in range(r.shape[1]):
        wealth = np.maximum(wealth - wd, 0) * (1 + r[:, t])
        path[:, t] = wealth
    return path
