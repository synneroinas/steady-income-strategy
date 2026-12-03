"""Steady Income Strategy (Group_BI) – interactive backtest.

Run locally:  pip install -r requirements.txt  &&  streamlit run app.py
The calculations are in strategy.py and are the same as in our notebook.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import streamlit as st

import strategy as sg

st.set_page_config(page_title="Steady Income Strategy", page_icon="📈", layout="wide")
COL = {'Strategy': '#123B3A', 'Static mix': '#B5893C', 'S&P 500': '#8C939B', 'Short Treasuries': '#9FB0BF',
       'VTINX': '#7A5C99'}
MAX_LOSS = 0.10   # the client's loss limit (month-end values)


@st.cache_data(ttl=24 * 3600, show_spinner="Downloading prices from Yahoo Finance and data from FRED ...")
def load():
    prices = sg.download_prices()
    tb3ms = sg.fred_series('TB3MS')
    cpi = sg.fred_series('CPIAUCSL')
    return prices, tb3ms, cpi


@st.cache_data(show_spinner=False)
def run(target, window, w_max, lag, cost):
    d = sg.prepare(*load())
    w = sg.target_weights(d, target, window, w_max, lag)
    bt = sg.run_backtest(d, w, cost)
    w_static = sg.static_share(d, target, w_max)
    static = sg.run_backtest(d, pd.Series(w_static, index=d['months']), cost)
    r = d['monthly_ret']
    rets = pd.DataFrame({'Strategy': bt['net'], 'Static mix': static['net'], 'S&P 500': r[sg.MKT],
                         'Short Treasuries': r[sg.BILL], 'VTINX': r[sg.PEER]})
    return d, bt, static, w_static, rets


@st.cache_data(show_spinner="Simulating retirements ...")
def monte_carlo(real, rate, years, n_sim):
    idx = sg.block_indices(len(real), years, n_sim)
    R = real.values
    out = {}
    for j, name in enumerate(real.columns):
        p = sg.simulate(R[idx, j], rate)
        out[name] = {'Money lasts': np.mean(p[:, -1] > 0),
                     'Below 70% within 5 years': np.mean(p[:, :60].min(axis=1) < 0.70),
                     'Median savings at the end (start-year USD)': sg.W0 * np.median(p[:, -1])}
    return pd.DataFrame(out)


def fmt(v, kind):
    if pd.isna(v):
        return '–'
    return f'{v:.2%}' if kind == 'pct' else f'{v:.2f}'


# ------------------------------------------------------------------ sidebar
st.sidebar.header('Allocation rule')
target = st.sidebar.slider('Target volatility (% a year)', 2.0, 10.0, 5.0, 0.5) / 100
window = st.sidebar.select_slider('Volatility window (trading days)', options=[21, 42, 63, 126, 189, 252], value=126)
w_max = st.sidebar.slider('Maximum stock share (%)', 20, 100, 60, 5) / 100
lag = 2 if st.sidebar.checkbox('Use a signal one month older') else 1
st.sidebar.header('Implementation')
cost_bps = st.sidebar.slider('Trading cost (basis points of value traded)', 0, 100, 10, 5)
st.sidebar.header('Retirement')
rate = st.sidebar.slider('Withdrawal rate (% of start, raised with inflation)', 2.0, 6.0, 3.5, 0.25) / 100
years = st.sidebar.select_slider('Retirement length (years)', options=[20, 25, 30, 35], value=30)
n_sim = st.sidebar.select_slider('Simulated retirements', options=[1_000, 2_000, 5_000, 10_000], value=10_000)
st.sidebar.caption('Default values are the strategy in our prospectus.')

# ------------------------------------------------------------------ main
st.title('📈 Steady Income Strategy')
st.markdown(
    "*A volatility-targeted income portfolio for retirees.* Each month the stock share is "
    f"**min({w_max:.0%}, {target:.1%} ÷ volatility of VYM over the last {window} trading days)**, decided on the "
    "last trading day of the previous month; the rest is in short-term Treasuries (SHV). "
    "Change the assumptions on the left. Backtest January 2008 – December 2025, monthly, net of trading costs."
)

try:
    d, bt, static, w_static, rets = run(target, window, w_max, lag, cost_bps / 10_000)
except Exception as exc:
    st.error(f'Could not load the data ({exc}). Yahoo Finance sometimes limits requests: '
             'please reload the page in a minute.')
    st.stop()

L = np.log(1 + rets)
rf_log = d['rf_log']
perf_static = {c: sg.performance(L[c], L['Static mix'], rf_log) for c in L}
perf_spy = {c: sg.performance(L[c], L['S&P 500'], rf_log) for c in L}
s, b = perf_static['Strategy'], perf_static['Static mix']
mdd = s['Maximum drawdown']

c1, c2, c3, c4 = st.columns(4)
c1.metric('Average return (a year)', fmt(s['Annualized average return'], 'pct'),
          f"{s['Annualized average return'] - b['Annualized average return']:+.2%} vs static mix")
c2.metric('Volatility (a year)', fmt(s['Annualized volatility'], 'pct'), f'target {target:.1%}', delta_color='off')
within = mdd <= MAX_LOSS + 1e-12
c3.metric('Largest fall at a month-end', f'−{mdd:.2%}',
          'within the 10% limit' if within else 'exceeds the 10% limit',
          delta_color='normal' if within else 'inverse')
c4.metric('Sharpe ratio', fmt(s['Sharpe ratio'], 'num'), f"static mix {b['Sharpe ratio']:.2f}", delta_color='off')

tab1, tab2, tab3 = st.tabs(['Performance', 'Risk and stock share', 'Withdrawals'])

# ---- performance
with tab1:
    cum = L.cumsum().apply(np.exp)
    cum.loc[pd.Timestamp(sg.PRE_SAMPLE_END)] = 1.0
    cum = cum.sort_index()
    fig, ax = plt.subplots(figsize=(10, 4.4))
    for name in ['Short Treasuries', 'VTINX', 'S&P 500', 'Static mix', 'Strategy']:
        label = f'{name} ({w_static:.1%} VYM)' if name == 'Static mix' else name
        ax.plot(cum[name], color=COL[name], lw=2.4 if name == 'Strategy' else 1.3,
                label=f'{label}  {cum[name].iloc[-1]:.2f}')
    ax.set_yscale('log'); ax.set_yticks([0.5, 1, 2, 4, 6])
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f'{v:g}'))
    ax.yaxis.set_minor_formatter(mtick.NullFormatter())
    ax.set_ylabel('Value of 1 USD (log scale)'); ax.set_title('Value of 1 USD invested in January 2008, net of trading costs', loc='left')
    ax.grid(alpha=0.3); ax.spines[['top', 'right']].set_visible(False)
    ax.legend(frameon=False, loc='upper left')
    st.pyplot(fig)

    n_years = len(d['months']) / 12
    rows = {}
    for c in L.columns:
        p, q = perf_static[c], perf_spy[c]
        rows[c] = {
            'Annual. average return': fmt(p['Annualized average return'], 'pct'),
            'Annual. volatility': fmt(p['Annualized volatility'], 'pct'),
            'Sharpe ratio (standard error)': f"{p['Sharpe ratio']:.2f} ({sg.sharpe_se(p['Sharpe ratio'], n_years):.2f})",
            'Max. drawdown, month-end': f"−{p['Maximum drawdown']:.2%}",
            'Beta vs static mix': '–' if c == 'Static mix' else fmt(p['Beta'], 'num'),
            'Alpha vs static mix (t-stat.)': '–' if c == 'Static mix' else f"{p['Alpha (annualized)']:.2%} ({p['t-statistic of alpha']:.2f})",
            'Information ratio vs static mix': '–' if c == 'Static mix' else fmt(p['Information ratio'], 'num'),
            'Beta vs S&P 500': '–' if c == 'S&P 500' else fmt(q['Beta'], 'num'),
            'Alpha vs S&P 500 (t-stat.)': '–' if c == 'S&P 500' else f"{q['Alpha (annualized)']:.2%} ({q['t-statistic of alpha']:.2f})",
            'Information ratio vs S&P 500': '–' if c == 'S&P 500' else fmt(q['Information ratio'], 'num'),
        }
    st.subheader('Performance and risk measures')
    st.table(pd.DataFrame(rows))
    st.caption('Monthly log returns net of trading costs; means × 12, standard deviations × √12. The Sharpe ratio uses '
               'the 3-month T-bill rate of the previous month (FRED TB3MS); its standard error follows Lo (2002). '
               'Beta is not annualized; a t-statistic above about 2 means that an alpha is unlikely to be luck. '
               f'The static mix holds a fixed {w_static:.1%} in VYM = target volatility ÷ S&P 500 volatility 1993–2007 '
               f'({d["vol_pre"]:.1%}), rebalanced monthly at the same cost.')

# ---- risk
with tab2:
    left, right = st.columns(2)
    with left:
        fig2, ax2 = plt.subplots(figsize=(6, 3.8))
        ax2.fill_between(bt.index, 0, bt['w_eq'].values, color=COL['Strategy'], alpha=0.85, lw=0)
        ax2.axhline(w_max, color=COL['Static mix'], ls='--', lw=1, label=f'cap {w_max:.0%}')
        ax2.axhline(w_static, color=COL['S&P 500'], ls=':', lw=1.2, label=f'static mix {w_static:.1%}')
        ax2.yaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
        ax2.set_title('Stock share held each month', loc='left'); ax2.legend(frameon=False, fontsize=9)
        ax2.grid(alpha=0.3); ax2.spines[['top', 'right']].set_visible(False)
        st.pyplot(fig2)
        n_years = len(bt) / 12
        st.caption(f"Average stock share {bt['w_eq'].mean():.1%}, lowest {bt['w_eq'].min():.1%}, at the cap in "
                   f"{int((bt['w_eq'] >= w_max - 1e-9).sum())} of {len(bt)} months. Turnover "
                   f"{bt['turnover'].iloc[1:].sum() / n_years:.1%} a year (static mix "
                   f"{static['turnover'].iloc[1:].sum() / n_years:.1%}).")
    with right:
        fig3, ax3 = plt.subplots(figsize=(6, 3.8))
        path = L.cumsum().apply(np.exp)
        for name in ['S&P 500', 'VTINX', 'Static mix', 'Strategy']:
            hwm = np.maximum(path[name].cummax(), 1.0)
            ax3.plot(-(hwm - path[name]) / hwm, color=COL[name], lw=2.2 if name == 'Strategy' else 1.1, label=name)
        ax3.axhline(-MAX_LOSS, color='black', ls='--', lw=1, label='limit 10%')
        ax3.set_ylim(-0.55, 0.02)
        ax3.yaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
        ax3.set_title('Loss since the previous peak (month-ends)', loc='left'); ax3.legend(frameon=False, fontsize=8)
        ax3.grid(alpha=0.3); ax3.spines[['top', 'right']].set_visible(False)
        st.pyplot(fig3)

# ---- withdrawals
with tab3:
    st.markdown(f'A retiree starts with **USD {sg.W0:,.0f}** in January 2008 and withdraws **{rate:.2%}** of that '
                'amount a year, paid monthly and raised with consumer prices (FRED CPIAUCSL).')
    fig4, ax4 = plt.subplots(figsize=(10, 3.6))
    hist = {}
    for name in ['Short Treasuries', 'VTINX', 'S&P 500', 'Static mix', 'Strategy']:
        p, paid = sg.history_path(rets[name], d['infl'], rate)
        ax4.plot(p / 1e6, color=COL[name], lw=2.2 if name == 'Strategy' else 1.2, label=name)
        hist[name] = {'Withdrawn 2008–2025': f'{paid:,.0f}', 'Value at the end of 2025': f'{p.iloc[-1]:,.0f}',
                      'Lowest value': f'{p.min():,.0f}'}
    ax4.axhline(1, color='black', ls='--', lw=0.8)
    ax4.set_ylabel('USD million'); ax4.set_title('Historical path, 2008–2025', loc='left')
    ax4.grid(alpha=0.3); ax4.spines[['top', 'right']].set_visible(False)
    ax4.legend(frameon=False, ncol=5, fontsize=8, loc='upper left')
    st.pyplot(fig4)
    st.table(pd.DataFrame(hist).T)

    st.subheader(f'{n_sim:,} simulated {years}-year retirements')
    real = (1 + rets).div(1 + d['infl'], axis=0) - 1
    mc = monte_carlo(real, rate, years, n_sim)
    cols = st.columns(4)
    for col, name in zip(cols, ['Strategy', 'Static mix', 'VTINX', 'S&P 500']):
        ok = mc.loc['Money lasts', name]
        col.metric(name, f'{ok:.1%}', 'money lasts · meets 90%' if ok >= 0.9 else 'money lasts · below 90%',
                   delta_color='normal' if ok >= 0.9 else 'inverse')
    show = mc.copy().astype(object)
    for r_ in show.index:
        show.loc[r_] = [f'{v:,.0f}' if 'USD' in r_ else f'{v:.1%}' for v in mc.loc[r_]]
    st.table(show)
    st.caption('Each simulation strings together randomly drawn 12-month blocks of the historical monthly returns '
               'after inflation, so turbulent months stay together; withdrawals are constant after inflation. '
               'Same seed as the notebook. The simulation cannot produce a month worse than the worst month in '
               'the sample, so the probabilities are estimates, not forecasts. Criterion: the money lasts in at '
               'least 90% of retirements.')

st.divider()
st.caption('Past performance is not a reliable indicator of future results. Group_BI, 2270 Financial Modeling. '
           'Data: Yahoo Finance via yfinance (VYM, SHV, SPY, VTINX), FRED (TB3MS, CPIAUCSL).')
