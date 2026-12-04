"""Steady Income Strategy (Group_BI) – an interactive guide for retirees.

Run locally:  pip install -r requirements.txt  &&  streamlit run app.py
All calculations are in strategy.py and are the same as in our notebook.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker as mtick
import streamlit as st

import strategy as sg

st.set_page_config(page_title="Steady Income Strategy", layout="wide", initial_sidebar_state="collapsed")

GREEN, GOLD, GREY, LIGHT, PURPLE = "#123B3A", "#B5893C", "#8C939B", "#BFC8D0", "#7A5C99"
INK, MUTED, PAPER = "#1E2A32", "#5E6A73", "#FAF8F4"
OK, WARN = "#2E6B4F", "#A4461E"
NAMES = {"Strategy": "Steady Income Strategy", "Static mix": "Fixed mix of the same funds",
         "VTINX": "Vanguard retirement fund (VTINX)", "S&P 500": "Stock market (S&P 500)",
         "Short Treasuries": "Short-term Treasuries only"}
COLORS = {"Strategy": GREEN, "Static mix": GOLD, "VTINX": PURPLE, "S&P 500": GREY, "Short Treasuries": LIGHT}
CRISES = [("Financial\ncrisis", "2008-09-01", "2009-03-31", "left"), ("COVID-19 ", "2020-02-01", "2020-04-30", "right"),
          ("Inflation\nshock", "2022-01-01", "2022-10-31", "left")]

st.markdown(f"""
<style>
html {{ font-size: 18px; }}
.block-container {{ max-width: 1120px; padding-top: 3.6rem; padding-bottom: 3rem; }}
h1, h2, h3 {{ font-family: Georgia, 'Times New Roman', serif !important; color: {GREEN} !important; font-weight: 600 !important; }}
h1 {{ font-size: 2.6rem !important; margin-bottom: .2rem; }}
h2 {{ font-size: 1.55rem !important; margin-top: 1.6rem !important; }}
.overline {{ font-size: .78rem; letter-spacing: .12em; text-transform: uppercase; color: {MUTED}; margin-bottom: .2rem; }}
.lead {{ font-size: 1.15rem; color: {INK}; max-width: 46rem; line-height: 1.55; }}
.card {{ background: #FFFFFF; border: 1px solid #E4DED3; border-radius: 12px; padding: 1.1rem 1.3rem 1.2rem; min-height: 15.5rem; }}
.card .label {{ font-size: .78rem; letter-spacing: .08em; text-transform: uppercase; color: {MUTED}; }}
.card .value {{ font-family: Georgia, serif; font-size: 2.35rem; color: {GREEN}; line-height: 1.15; margin: .35rem 0 .25rem; }}
.card .note {{ font-size: .92rem; color: {INK}; line-height: 1.45; }}
.verdict {{ margin-top: .6rem; font-size: .92rem; font-weight: 600; }}
.ok {{ color: {OK}; }} .warn {{ color: {WARN}; }}
table.cmp {{ width: 100%; border-collapse: collapse; font-size: .92rem; background: #FFFFFF; border-radius: 10px; overflow: hidden; }}
table.cmp th {{ text-align: right; font-weight: 600; color: {MUTED}; font-size: .78rem; letter-spacing: .04em; text-transform: uppercase;
               padding: .7rem .8rem; border-bottom: 1px solid #E4DED3; }}
table.cmp th:first-child, table.cmp td:first-child {{ text-align: left; }}
table.cmp td {{ text-align: right; padding: .65rem .8rem; border-bottom: 1px solid #F0ECE4; }}
table.cmp tr.mine td {{ background: #EEF3F1; font-weight: 600; color: {GREEN}; }}
.dot {{ display: inline-block; width: .7rem; height: .7rem; border-radius: 50%; margin-right: .5rem; vertical-align: middle; }}
.step {{ font-size: .98rem; line-height: 1.55; margin-bottom: .7rem; }}
.step b {{ color: {GREEN}; }}
.small {{ font-size: .82rem; color: {MUTED}; line-height: 1.5; }}
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ calculations (cached)
@st.cache_data(ttl=24 * 3600, show_spinner="Loading market data from Yahoo Finance and FRED ...")
def load():
    return sg.download_prices(), sg.fred_series('TB3MS'), sg.fred_series('CPIAUCSL')


@st.cache_data(show_spinner=False)
def run(target, window, w_max, lag, cost):
    d = sg.prepare(*load())
    w = sg.target_weights(d, target, window, w_max, lag)
    bt = sg.run_backtest(d, w, cost)
    w_static = sg.static_share(d, target, w_max)
    static = sg.run_backtest(d, pd.Series(w_static, index=d['months']), cost)
    r = d['monthly_ret']
    rets = pd.DataFrame({'Strategy': bt['net'], 'Static mix': static['net'], 'VTINX': r[sg.PEER],
                         'S&P 500': r[sg.MKT], 'Short Treasuries': r[sg.BILL]})
    return d, bt, static, w_static, rets


@st.cache_data(show_spinner="Simulating thousands of retirements ...")
def monte_carlo(real, rate, years, n_sim):
    idx = sg.block_indices(len(real), years, n_sim)
    R = real.values
    out = {}
    for j, name in enumerate(real.columns):
        p = sg.simulate(R[idx, j], rate)
        out[name] = {'lasts': float(np.mean(p[:, -1] > 0)),
                     'below70': float(np.mean(p[:, :60].min(axis=1) < 0.70)),
                     'median_end': float(np.median(p[:, -1]))}
    return out


def num(x, pct=False):
    x = 0.0 if abs(x) < (0.00005 if pct else 0.005) else x
    return f"{x:.2%}" if pct else f"{x:.2f}"


def usd(x):
    return f"${x:,.0f}"


def card(label, value, note, verdict=None, good=True):
    v = f'<div class="verdict {"ok" if good else "warn"}">{verdict}</div>' if verdict else ""
    return f'<div class="card"><div class="label">{label}</div><div class="value">{value}</div><div class="note">{note}</div>{v}</div>'


def style_axes(ax):
    ax.set_facecolor(PAPER)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#C9CFD4")
    ax.tick_params(colors=INK, labelsize=12, length=0)
    ax.grid(axis="y", color="#ECEFF1", lw=0.8)
    ax.set_xticks([pd.Timestamp(f"{y}-01-01") for y in range(2008, 2027, 2)])
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))


def shade_crises(ax, top):
    for label, a, b, ha in CRISES:
        ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color="#F3EEE4", zorder=0, lw=0)
        ax.text(pd.Timestamp(a) if ha == "right" else pd.Timestamp(a) + pd.Timedelta(days=40), top, label,
                fontsize=10.5, color=MUTED, va="top", ha=ha)


# ------------------------------------------------------------------ header
st.markdown('<div class="overline">Investor guide · Group_BI · 2270 Financial Modeling</div>', unsafe_allow_html=True)
st.title("Steady Income Strategy")
st.markdown('<p class="lead">For retirees who live off their savings and do not want to see them fall by much. '
            'Each month the portfolio is split between high-dividend US stocks and short-term US Treasuries. '
            'When markets become turbulent, money moves into Treasuries automatically.</p>', unsafe_allow_html=True)

# ------------------------------------------------------------------ 1. your plan
st.header("1  Your plan")
c1, c2, c3, c4 = st.columns(4)
with c1:
    savings = st.select_slider("Your savings", options=[250_000, 500_000, 750_000, 1_000_000, 1_500_000, 2_000_000, 3_000_000, 5_000_000],
                               value=1_000_000, format_func=lambda x: f"${x:,.0f}")
with c2:
    rate = st.slider("Yearly withdrawal (% of savings)", 2.0, 6.0, 3.5, 0.25) / 100
with c3:
    years = st.select_slider("Years the money must last", options=[20, 25, 30, 35], value=30)
with c4:
    loss_limit = st.select_slider("Largest fall you can accept", options=[0.04, 0.06, 0.08, 0.10, 0.12, 0.16, 0.20],
                                  value=0.10, format_func=lambda x: f"{x:.0%}")
st.markdown(f'<p class="small">Your first-year income: <b>{usd(savings * rate / 12)} a month</b> '
            f'({usd(savings * rate)} a year), raised every year with inflation.</p>', unsafe_allow_html=True)

with st.expander("Adviser settings"):
    a1, a2, a3, a4 = st.columns(4)
    with a1:
        window = st.select_slider("Volatility window (trading days)", options=[21, 42, 63, 126, 189, 252], value=126)
    with a2:
        w_max = st.slider("Maximum stock share (%)", 20, 100, 60, 5) / 100
    with a3:
        cost_bps = st.slider("Trading cost (basis points)", 0, 100, 10, 5)
    with a4:
        n_sim = st.select_slider("Simulated retirements", options=[1_000, 2_000, 5_000, 10_000], value=10_000)
    lag = 2 if st.checkbox("Use a signal one month older (robustness check)") else 1
    st.markdown(f'<p class="small">The largest fall you can accept sets the risk target: a target volatility of half '
                f'that fall ({loss_limit / 2:.1%} a year), because a bad year is about two standard deviations.</p>',
                unsafe_allow_html=True)

target = loss_limit / 2
try:
    d, bt, static, w_static, rets = run(target, window, w_max, lag, cost_bps / 10_000)
except Exception as exc:
    st.error(f"The market data could not be loaded ({exc}). Yahoo Finance sometimes limits requests: "
             "please reload the page in a minute.")
    st.stop()

L = np.log(1 + rets)
perf = {c: sg.performance(L[c], L['Static mix'], d['rf_log']) for c in L}
real = (1 + rets).div(1 + d['infl'], axis=0) - 1
mc = monte_carlo(real, rate, years, n_sim)

# ------------------------------------------------------------------ 2. the answer
st.header("2  What you can expect")
lasts = mc['Strategy']['lasts']
mdd = perf['Strategy']['Maximum drawdown']
k1, k2, k3 = st.columns(3)
k1.markdown(card("Your monthly income", usd(savings * rate / 12),
                 f"{rate:.2%} of your savings in the first year, then raised with inflation."), unsafe_allow_html=True)
k2.markdown(card(f"Money lasts {years} years", f"{lasts:.1%}",
                 f"of {n_sim:,} simulated retirements built from the market history since 2008.",
                 "Meets our standard of at least 90%" if lasts >= 0.9 else "Below our 90% standard: consider withdrawing less",
                 lasts >= 0.9), unsafe_allow_html=True)
k3.markdown(card("Largest fall since 2008", f"−{usd(savings * mdd)}",
                 f"{mdd:.1%} below the previous high, at a month-end (before withdrawals).",
                 f"Within your {loss_limit:.0%} limit" if mdd <= loss_limit + 1e-12 else f"Above your {loss_limit:.0%} limit",
                 mdd <= loss_limit + 1e-12), unsafe_allow_html=True)

# ------------------------------------------------------------------ 3. history
st.header("3  If you had retired in January 2008")
paths, paid = {}, None
for name in ['S&P 500', 'VTINX', 'Static mix', 'Strategy']:
    paths[name], paid = sg.history_path(rets[name], d['infl'], rate, savings)
p = paths['Strategy']
st.markdown(f'<p class="lead" style="font-size:1rem">You would have withdrawn <b>{usd(paid)}</b> over 18 years, through '
            f'the financial crisis, COVID-19 and the 2022 inflation shock. At the end of 2025 your savings would still be '
            f'<b>{usd(p.iloc[-1])}</b>. Their lowest point was <b>{usd(p.min())}</b> in {p.idxmin():%B %Y}.</p>',
            unsafe_allow_html=True)

fig, ax = plt.subplots(figsize=(11, 4.6), facecolor=PAPER)
top = max(paths[n].max() for n in paths) / 1e6
shade_crises(ax, top * 1.07)
ends = sorted(paths, key=lambda n: paths[n].iloc[-1])
label_y, prev = {}, -1
for n in ends:
    y = paths[n].iloc[-1] / 1e6
    label_y[n] = max(y, prev + top * 0.085)
    prev = label_y[n]
for n in ['S&P 500', 'VTINX', 'Static mix', 'Strategy']:
    ax.plot(paths[n].index, paths[n] / 1e6, color=COLORS[n], lw=3.0 if n == 'Strategy' else 1.5, zorder=3)
    ax.annotate(f"{NAMES[n]}  {usd(paths[n].iloc[-1])}", (paths[n].index[-1], label_y[n]),
                xytext=(8, 0), textcoords="offset points", va="center", fontsize=12,
                color=COLORS[n], fontweight="bold" if n == 'Strategy' else "normal")
ax.axhline(savings / 1e6, color="#9AA3AB", ls=(0, (4, 3)), lw=1)
low_spy = paths['S&P 500']
ax.annotate(f"Stock market: savings fell to {usd(low_spy.min())}\nin {low_spy.idxmin():%B %Y}",
            (low_spy.idxmin(), low_spy.min() / 1e6), xytext=(40, -6), textcoords="offset points",
            fontsize=11.5, color="#5E6A73", va="center",
            arrowprops=dict(arrowstyle="-", color="#9AA3AB", lw=0.8))
style_axes(ax)
ax.set_ylim(0, top * 1.12)
ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"${v:.1f}m"))
ax.set_xlim(pd.Timestamp("2007-12-01"), pd.Timestamp("2031-06-30"))
ax.spines["bottom"].set_bounds(mdates.date2num(pd.Timestamp("2007-12-01")), mdates.date2num(pd.Timestamp("2026-01-31")))
fig.tight_layout()
st.pyplot(fig)
st.markdown(f'<p class="small">Savings after each month\'s withdrawal of {rate:.2%} a year (raised with inflation), '
            f'net of trading costs. Shaded: market crises. Dashed line: your starting savings.</p>', unsafe_allow_html=True)

# ------------------------------------------------------------------ 4. compare
st.header("4  How it compares")
rows = ""
for n in ['Strategy', 'Static mix', 'VTINX', 'S&P 500', 'Short Treasuries']:
    hp, _ = sg.history_path(rets[n], d['infl'], rate, savings)
    pf = perf[n]
    rows += (f'<tr class="{"mine" if n == "Strategy" else ""}"><td><span class="dot" style="background:{COLORS[n]}"></span>{NAMES[n]}</td>'
             f'<td>{mc[n]["lasts"]:.1%}</td><td>−{pf["Maximum drawdown"]:.1%}</td>'
             f'<td>{mc[n]["below70"]:.1%}</td><td>{usd(hp.iloc[-1])}</td>'
             f'<td>{pf["Annualized average return"]:.1%}</td></tr>')
st.markdown(f"""<table class="cmp"><tr><th>Portfolio</th><th>Money lasts {years} years</th><th>Largest fall since 2008</th>
<th>Savings below 70% within 5 years</th><th>Savings at the end of 2025*</th><th>Average return a year</th></tr>{rows}</table>""",
            unsafe_allow_html=True)
st.markdown(f'<p class="small">* Retired in January 2008 with {usd(savings)}, withdrawing {rate:.2%} a year. '
            f'The fixed mix holds {w_static:.1%} in stocks at all times. VTINX is a real Vanguard fund for retirees.</p>',
            unsafe_allow_html=True)

# ------------------------------------------------------------------ 5. how it works
st.header("5  How the strategy works")
left, right = st.columns([2, 3])
with left:
    feb20 = bt['w_eq'].loc['2020-02'].iloc[0]
    low20 = bt['w_eq'].loc['2020'].min()
    st.markdown(f"""
<div class="step"><b>Two funds.</b> High-dividend US stocks (Vanguard VYM) for income and growth, and short-term US
Treasuries (iShares SHV), which barely move in value.</div>
<div class="step"><b>One rule, once a month.</b> When the stock market has been calm, more goes into stocks (at most
{w_max:.0%}). When it has been turbulent, more goes into Treasuries.</div>
<div class="step"><b>Example: COVID-19.</b> In February 2020 the portfolio held {feb20:.0%} in stocks. As markets swung,
the rule cut this to {low20:.0%}, which kept the fall small.</div>
<div class="step"><b>No forecasts.</b> The rule only looks at the past six months; it never tries to predict the market.</div>
""", unsafe_allow_html=True)
with right:
    fig2, ax2 = plt.subplots(figsize=(6, 3.9), facecolor=PAPER)
    shade_crises(ax2, 0.78)
    ax2.fill_between(bt.index, 0, bt['w_eq'].values, color=GREEN, alpha=0.9, step="pre", lw=0, zorder=2)
    ax2.axhline(w_max, color=GOLD, ls=(0, (4, 3)), lw=1.2, zorder=3)
    ax2.text(bt.index[-1], w_max + 0.015, f"limit {w_max:.0%}", color=GOLD, fontsize=11, ha="right")
    style_axes(ax2)
    ax2.set_ylim(0, 0.8)
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
    ax2.set_title("Share of the savings in stocks, each month", loc="left", fontsize=13, color=INK)
    ax2.set_xticks([pd.Timestamp(f"{y}-01-01") for y in range(2008, 2027, 3)])
    fig2.tight_layout()
    st.pyplot(fig2)

# ------------------------------------------------------------------ adviser section
with st.expander("For advisers: performance measures and assumptions"):
    cum = L.cumsum().apply(np.exp)
    cum.loc[pd.Timestamp(sg.PRE_SAMPLE_END)] = 1.0
    cum = cum.sort_index()
    fig3, ax3 = plt.subplots(figsize=(10, 3.8), facecolor=PAPER)
    for n in ['Short Treasuries', 'S&P 500', 'VTINX', 'Static mix', 'Strategy']:
        ax3.plot(cum[n], color=COLORS[n], lw=2.4 if n == 'Strategy' else 1.3, label=f"{NAMES[n]}  {cum[n].iloc[-1]:.2f}")
    style_axes(ax3)
    ax3.set_yscale("log"); ax3.set_yticks([0.5, 1, 2, 4, 6])
    ax3.yaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"{v:g}"))
    ax3.yaxis.set_minor_formatter(mtick.NullFormatter())
    ax3.set_title("Value of 1 USD invested in January 2008 (log scale, no withdrawals)", loc="left", fontsize=11, color=INK)
    ax3.legend(frameon=False, fontsize=9, loc="upper left")
    fig3.tight_layout()
    st.pyplot(fig3)

    spy = {c: sg.performance(L[c], L['S&P 500'], d['rf_log']) for c in L}
    n_years = len(d['months']) / 12
    tab = {}
    for c in ['Strategy', 'Static mix', 'VTINX', 'S&P 500', 'Short Treasuries']:
        p_, q_ = perf[c], spy[c]
        tab[NAMES[c]] = {
            'Annualized average return': f"{p_['Annualized average return']:.2%}",
            'Annualized volatility': f"{p_['Annualized volatility']:.2%}",
            'Sharpe ratio (standard error)': f"{p_['Sharpe ratio']:.2f} ({sg.sharpe_se(p_['Sharpe ratio'], n_years):.2f})",
            'Maximum drawdown (month-end)': f"−{p_['Maximum drawdown']:.2%}",
            'Beta vs fixed mix': '–' if c == 'Static mix' else num(p_['Beta']),
            'Alpha vs fixed mix (t-statistic)': '–' if c == 'Static mix' else f"{p_['Alpha (annualized)']:.2%} ({p_['t-statistic of alpha']:.2f})",
            'Information ratio vs fixed mix': '–' if c == 'Static mix' else num(p_['Information ratio']),
            'Beta vs S&P 500': '–' if c == 'S&P 500' else num(q_['Beta']),
            'Alpha vs S&P 500 (t-statistic)': '–' if c == 'S&P 500' else f"{q_['Alpha (annualized)']:.2%} ({q_['t-statistic of alpha']:.2f})",
            'Information ratio vs S&P 500': '–' if c == 'S&P 500' else num(q_['Information ratio']),
        }
    st.table(pd.DataFrame(tab))
    turn = bt['turnover'].iloc[1:].sum() / n_years
    st.markdown(f"""<p class="small">Backtest January 2008 – December 2025, monthly. Stock share = min({w_max:.0%},
{target:.1%} ÷ volatility of VYM's daily log returns over the last {window} trading days), decided on the last trading
day of the previous month and traded at that day's close. Average stock share {bt['w_eq'].mean():.1%}, turnover {turn:.1%}
a year, trading cost {cost_bps} basis points of the value traded. The fixed mix holds {w_static:.1%} in stocks
(= {target:.1%} ÷ S&P 500 volatility 1993–2007, {d['vol_pre']:.1%}), rebalanced monthly at the same cost.
All measures use monthly log returns net of costs; means × 12, standard deviations × √12; the Sharpe ratio uses the
3-month T-bill rate of the previous month (FRED TB3MS), its standard error follows Lo (2002); beta is not annualized.
Retirement simulations: {n_sim:,} retirements of {years} years built from randomly drawn 12-month blocks of the monthly
returns after inflation (CPIAUCSL), same seed as our notebook; withdrawals constant after inflation.</p>""",
                unsafe_allow_html=True)

st.markdown('<p class="small" style="margin-top:2rem">Past performance does not guarantee future results; the simulations '
            'are estimates, not forecasts. This is a student project for 2270 Financial Modeling (Group_BI), not investment '
            'advice. Data: Yahoo Finance via yfinance (VYM, SHV, SPY, VTINX) and FRED (TB3MS, CPIAUCSL). '
            'Source code: github.com/synneroinas/steady-income-strategy</p>', unsafe_allow_html=True)
