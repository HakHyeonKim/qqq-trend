import time
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(page_title="QQQ · M7 장기추세선", layout="centered")

# 모바일 터치 스크롤 안정화 및 요약 표 스타일
st.markdown(
    """
<style>
div[data-testid="stPlotlyChart"] .js-plotly-plot,
div[data-testid="stPlotlyChart"] .plotly .draglayer {
    touch-action: pan-y !important;
}
.summary-table-wrap {
    width: 100%;
    overflow-x: hidden;
    border: 1px solid rgba(128, 128, 128, 0.25);
    border-radius: 8px;
}
.summary-table {
    width: 100%;
    table-layout: fixed;
    border-collapse: separate;
    border-spacing: 0;
    font-size: 12.5px;
    font-variant-numeric: tabular-nums;
    margin: 0;
}
.summary-table thead th {
    background-color: var(--secondary-background-color, #f0f2f6);
    color: var(--text-color, #111111);
    font-weight: 600;
    padding: 8px 3px;
    border-bottom: 1px solid rgba(128, 128, 128, 0.3);
    white-space: nowrap;
}
.summary-table tbody td {
    padding: 8px 3px;
    border-bottom: 1px solid rgba(128, 128, 128, 0.14);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.summary-table tbody tr:last-child td {
    border-bottom: none;
}
.summary-table th:nth-child(1),
.summary-table td:nth-child(1) {
    width: 17%;
    text-align: left;
    padding-left: 7px;
    font-weight: 600;
}
.summary-table th:nth-child(2),
.summary-table td:nth-child(2) {
    width: 17%;
    text-align: right;
}
.summary-table th:nth-child(3),
.summary-table td:nth-child(3) {
    width: 17%;
    text-align: right;
}
.summary-table th:nth-child(4),
.summary-table td:nth-child(4) {
    width: 17%;
    text-align: right;
}
.summary-table th:nth-child(5),
.summary-table td:nth-child(5) {
    width: 16%;
    text-align: right;
}
.summary-table th:nth-child(6),
.summary-table td:nth-child(6) {
    width: 16%;
    text-align: right;
    padding-right: 7px;
}
.val-neg {
    color: #1E88E5;
}
.val-pos {
    color: #F4511E;
}
@media (max-width: 480px) {
    .summary-table {
        font-size: 11.5px;
    }
    .summary-table thead th,
    .summary-table tbody td {
        padding: 7px 2px;
    }
    .summary-table th:nth-child(1),
    .summary-table td:nth-child(1) {
        padding-left: 5px;
    }
    .summary-table th:nth-child(6),
    .summary-table td:nth-child(6) {
        padding-right: 5px;
    }
}
</style>
""",
    unsafe_allow_html=True,
)

BASE_START = "2008-01-01"
TNX_TICKER = "^TNX"
MIN_PIT_DAYS = 504  # 초기 약 2년(504거래일)은 표본 부족 왜곡 방지를 위해 NaN 처리

STOCKS = {
    "QQQ": {"ticker": "QQQ", "title": "QQQ 장기추세선"},
    "애플": {"ticker": "AAPL", "title": "애플 (AAPL) 장기추세선"},
    "마이크로소프트": {"ticker": "MSFT", "title": "마이크로소프트 (MSFT) 장기추세선"},
    "구글": {"ticker": "GOOGL", "title": "구글 (GOOGL) 장기추세선"},
    "아마존": {"ticker": "AMZN", "title": "아마존 (AMZN) 장기추세선"},
    "엔비디아": {"ticker": "NVDA", "title": "엔비디아 (NVDA) 장기추세선"},
    "메타": {"ticker": "META", "title": "메타 (META) 장기추세선"},
    "테슬라": {"ticker": "TSLA", "title": "테슬라 (TSLA) 장기추세선"},
}
ALL_TICKERS = tuple(cfg["ticker"] for cfg in STOCKS.values())


@st.cache_data(ttl=3600 * 6)
def load_all_price_data(tickers: tuple[str, ...], start: str):
    """QQQ, M7 및 미국 10년물 국채금리(^TNX) 일괄 다운로드 및 캐싱."""
    query_tickers = list(tickers) + [TNX_TICKER]
    raw = yf.download(query_tickers, start=start, progress=False)

    close_df = pd.DataFrame()
    if not raw.empty:
        if isinstance(raw.columns, pd.MultiIndex):
            if "Close" in raw.columns.get_level_values(0):
                close_df = raw["Close"].copy()
            elif "Close" in raw.columns.get_level_values(-1):
                close_df = raw.xs("Close", axis=1, level=-1).copy()
        elif "Close" in raw.columns:
            close_df = raw[["Close"]].copy()
            close_df.columns = [query_tickers[0]]

    close_df.index = pd.to_datetime(close_df.index)

    series_map = {}
    for t in query_tickers:
        if t in close_df.columns and not close_df[t].dropna().empty:
            s = close_df[t].dropna()
        else:
            # 일괄 조회에서 누락된 종목만 개별 재시도
            try:
                single = yf.download(t, start=start, progress=False)
                if isinstance(single.columns, pd.MultiIndex):
                    single.columns = single.columns.get_level_values(0)
                s = single["Close"].dropna()
                s.index = pd.to_datetime(s.index)
            except Exception:
                s = pd.Series(dtype=float)
        series_map[t] = s.sort_index()

    return series_map


@st.cache_resource
def _get_pe_cache_v2():
    """PE 조회 결과 캐시 (성공 6시간, 실패/누락 60초 유지해 '미제공' 고착 방지)."""
    return {}


def _clean_positive_float(val):
    if val is None:
        return None
    try:
        num = float(val)
        if np.isfinite(num) and num > 0:
            return num
    except (TypeError, ValueError):
        return None
    return None


def _fetch_stock_pe_uncached(ticker: str, last_close: float | None):
    """yfinance info → EPS 환산 → funds_data / quarterly_income_stmt / earnings_estimate 순으로 PER 조회."""
    t = yf.Ticker(ticker)
    info = {}
    last_err = None
    for attempt in range(2):
        try:
            info = t.info or {}
            if info:
                break
        except Exception as e:
            last_err = f"info: {type(e).__name__}: {e}"
            info = {}
        if attempt == 0:
            time.sleep(0.3)

    quote_type = str(info.get("quoteType", "")).upper()
    is_etf = quote_type == "ETF" or ticker == "QQQ"
    price = (
        _clean_positive_float(info.get("currentPrice"))
        or _clean_positive_float(info.get("regularMarketPrice"))
        or _clean_positive_float(info.get("previousClose"))
        or _clean_positive_float(last_close)
    )

    # 1) info 직접 필드
    trailing_pe = _clean_positive_float(info.get("trailingPE"))
    forward_pe = _clean_positive_float(info.get("forwardPE"))

    # 2) EPS 기반 환산 fallback
    if trailing_pe is None and price is not None:
        trailing_eps = (
            _clean_positive_float(info.get("trailingEps"))
            or _clean_positive_float(info.get("epsTrailingTwelveMonths"))
        )
        if trailing_eps is not None:
            trailing_pe = _clean_positive_float(price / trailing_eps)

    if forward_pe is None and price is not None:
        forward_eps = (
            _clean_positive_float(info.get("forwardEps"))
            or _clean_positive_float(info.get("epsForward"))
        )
        if forward_eps is not None:
            forward_pe = _clean_positive_float(price / forward_eps)

    # 3) 추가 fallback: ETF(funds_data) / 개별주(quarterly_income_stmt TTM EPS, earnings_estimate +1y)
    if trailing_pe is None and is_etf:
        try:
            eh = getattr(t.funds_data, "equity_holdings", None)
            if eh is not None and "Price/Earnings" in eh.index and ticker in eh.columns:
                ep_ratio = _clean_positive_float(eh.loc["Price/Earnings", ticker])
                if ep_ratio is not None:
                    trailing_pe = _clean_positive_float(1.0 / ep_ratio)
        except Exception as e:
            last_err = last_err or f"funds_data: {type(e).__name__}: {e}"

    if trailing_pe is None and not is_etf and price is not None:
        try:
            q_inc = t.quarterly_income_stmt
            if q_inc is not None and not q_inc.empty:
                for row_name in ("Diluted EPS", "Basic EPS"):
                    if row_name in q_inc.index:
                        eps_q = pd.to_numeric(q_inc.loc[row_name], errors="coerce").dropna().iloc[:4]
                        if len(eps_q) == 4:
                            ttm_eps = _clean_positive_float(eps_q.sum())
                            if ttm_eps is not None:
                                trailing_pe = _clean_positive_float(price / ttm_eps)
                                break
        except Exception as e:
            last_err = last_err or f"income_stmt: {type(e).__name__}: {e}"

    if forward_pe is None and not is_etf and price is not None:
        try:
            ee = t.earnings_estimate
            if ee is not None and not ee.empty and "+1y" in ee.index and "avg" in ee.columns:
                eps_1y = _clean_positive_float(ee.loc["+1y", "avg"])
                if eps_1y is not None:
                    forward_pe = _clean_positive_float(price / eps_1y)
        except Exception as e:
            last_err = last_err or f"earnings_estimate: {type(e).__name__}: {e}"

    return trailing_pe, forward_pe, is_etf, last_err


def load_stock_fundamentals(ticker: str, last_close: float | None = None):
    """성공 결과는 6시간 캐싱하고, 실패/누락은 60초 후 자동 재시도."""
    cache = _get_pe_cache_v2()
    now = time.time()
    cached = cache.get(ticker)
    if isinstance(cached, dict):
        if now - cached.get("fetched_at", 0) < cached.get("ttl", 0):
            return cached.get("trailing_pe"), cached.get("forward_pe"), cached.get("last_err")

    trailing_pe, forward_pe, is_etf, last_err = _fetch_stock_pe_uncached(ticker, last_close)
    is_complete = (
        (trailing_pe is not None and forward_pe is not None)
        or (is_etf and trailing_pe is not None)
    )
    ttl = 3600 * 6 if is_complete else 60
    cache[ticker] = {
        "trailing_pe": trailing_pe,
        "forward_pe": forward_pe,
        "fetched_at": now,
        "ttl": ttl,
        "last_err": last_err,
    }
    return trailing_pe, forward_pe, last_err


def format_pe(val):
    return f"{val:.1f}" if val is not None else "미제공"


def compute_trend_df(close_series: pd.Series, tnx_series: pd.Series):
    """전체 기간 회귀선, 밴드, σ 위치 및 당시 시점(Expanding Window) 회귀선 계산."""
    df = close_series.rename("Close").reset_index()
    df.columns = ["Date", "Close"]
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.dropna().sort_values("Date").reset_index(drop=True)

    # 2008-01-01 또는 실제 상장일 중 늦은 날부터 자동 시작됨
    df["Days"] = (df["Date"] - df["Date"].min()).dt.days.astype(float)
    df["Log_Close"] = np.log(df["Close"].astype(float))

    # 전체 기간 로그 선형 회귀 및 표준편차 밴드
    slope, intercept = np.polyfit(df["Days"], df["Log_Close"], 1)
    df["Trend_Log"] = slope * df["Days"] + intercept
    residuals = df["Log_Close"] - df["Trend_Log"]
    std_dev = residuals.std()

    df["Trend"] = np.exp(df["Trend_Log"])
    df["Upper_1"] = np.exp(df["Trend_Log"] + std_dev)
    df["Lower_1"] = np.exp(df["Trend_Log"] - std_dev)
    df["Upper_2"] = np.exp(df["Trend_Log"] + 2 * std_dev)
    df["Lower_2"] = np.exp(df["Trend_Log"] - 2 * std_dev)
    df["Disparity"] = ((df["Close"] - df["Trend"]) / df["Trend"]) * 100
    df["Band_Z"] = residuals / std_dev if std_dev > 0 else 0.0

    # 당시 시점 기준(Expanding Window) 누적 OLS 로그 선형 회귀 (O(N) 벡터화)
    x = df["Days"].to_numpy() / 1000.0
    y = df["Log_Close"].to_numpy()
    n = np.arange(1, len(x) + 1, dtype=float)
    sx = np.cumsum(x)
    sy = np.cumsum(y)
    sxx = np.cumsum(x * x)
    sxy = np.cumsum(x * y)
    denom = n * sxx - sx * sx

    with np.errstate(divide="ignore", invalid="ignore"):
        pit_slope = (n * sxy - sx * sy) / denom
        pit_intercept = (sy - pit_slope * sx) / n
        pit_trend = np.exp(pit_slope * x + pit_intercept)

    pit_trend[:MIN_PIT_DAYS] = np.nan
    df["PIT_Trend"] = pit_trend
    df["PIT_Disparity"] = ((df["Close"] - df["PIT_Trend"]) / df["PIT_Trend"]) * 100

    # 미국 10년물 국채금리(^TNX) 병합 (채권시장 휴장일은 직전 영업일 값 사용)
    if not tnx_series.empty:
        tnx_df = tnx_series.rename("TNX").reset_index()
        tnx_df.columns = ["Date", "TNX"]
        tnx_df["Date"] = pd.to_datetime(tnx_df["Date"])
        tnx_df = tnx_df.dropna().sort_values("Date")
        df = pd.merge_asof(df, tnx_df, on="Date", direction="backward")
    else:
        df["TNX"] = np.nan

    return df


def compute_log_ticks(y_pad_low: float, y_pad_high: float, years):
    """선택 종목 가격대와 기간에 맞춰 겹치지 않는 로그 스케일 Y축 눈금을 자동 생성."""
    all_candidate_ticks = [
        0.1, 0.2, 0.25, 0.5, 1, 2, 5, 10, 15, 20, 25, 30, 40, 50, 60, 75, 80,
        100, 125, 150, 200, 250, 300, 400, 500, 600, 800, 1000, 1200, 1600, 2000, 3200,
    ]
    if years is None or years >= 10:
        candidate_ticks = [0.1, 0.25, 0.5, 1, 2, 5, 10, 25, 50, 100, 200, 400, 800, 1600, 3200]
    elif years >= 3:
        candidate_ticks = [0.25, 0.5, 1, 2, 5, 10, 15, 25, 50, 75, 100, 150, 200, 300, 400, 600, 800, 1200, 1600, 3200]
    else:
        candidate_ticks = all_candidate_ticks

    log_span = max(np.log10(y_pad_high) - np.log10(y_pad_low), 1e-6)
    min_tick_gap = log_span * 0.12

    def _pick(candidates):
        selected = []
        for t in candidates:
            if y_pad_low <= t <= y_pad_high:
                if not selected or (np.log10(t) - np.log10(selected[-1])) >= min_tick_gap:
                    selected.append(t)
        return selected

    tick_vals = _pick(candidate_ticks)
    if len(tick_vals) < 3:
        tick_vals = _pick(all_candidate_ticks)
    return tick_vals, [f"{t:g}" for t in tick_vals]


# 데이터 로딩 및 전 종목 지표 사전 계산
price_map = load_all_price_data(ALL_TICKERS, BASE_START)
tnx_series = price_map.get(TNX_TICKER, pd.Series(dtype=float))

stock_dfs = {}
fundamentals_map = {}
pe_errors = {}
summary_records = []

for order_idx, (label, cfg) in enumerate(STOCKS.items()):
    ticker = cfg["ticker"]
    s = price_map.get(ticker, pd.Series(dtype=float))
    if s.empty:
        continue
    sdf = compute_trend_df(s, tnx_series)
    stock_dfs[label] = sdf

    last = sdf.iloc[-1]
    trailing_pe, forward_pe, pe_err = load_stock_fundamentals(ticker, float(last["Close"]))
    fundamentals_map[ticker] = (trailing_pe, forward_pe)
    if pe_err and (trailing_pe is None or (ticker != "QQQ" and forward_pe is None)):
        pe_errors[ticker] = pe_err
    summary_records.append({
        "order": order_idx,
        "label": label,
        "ticker": ticker,
        "date": last["Date"],
        "close": float(last["Close"]),
        "disparity": float(last["Disparity"]),
        "pit_disparity": float(last["PIT_Disparity"]) if pd.notna(last["PIT_Disparity"]) else np.nan,
        "band_z": float(last["Band_Z"]),
        "forward_pe": forward_pe,
        "tnx": float(last["TNX"]) if pd.notna(last["TNX"]) else np.nan,
    })

if not summary_records:
    st.error("주가 데이터를 불러오지 못했습니다. 잠시 후 다시 시도해 주세요.")
    st.stop()

latest_ref_date = max(r["date"] for r in summary_records)
latest_tnx_global = float(tnx_series.iloc[-1]) if not tnx_series.empty else np.nan

# 최상단 2개 탭 구성
tab_summary, tab_detail = st.tabs(["📊 전체 종목 요약", "📈 개별 종목 상세"])

# ==============================================================================
# 탭 1: 전체 종목 요약 대시보드
# ==============================================================================
with tab_summary:
    st.title("QQQ · M7 장기추세선")

    c1, c2 = st.columns(2)
    c1.metric("기준일", latest_ref_date.strftime("%Y년 %m월 %d일"))
    c2.metric("미국 10년물 국채금리", f"{latest_tnx_global:.2f}%" if np.isfinite(latest_tnx_global) else "미제공")

    sort_option = st.segmented_control(
        "정렬 기준",
        ["괴리율 낮은순", "괴리율 높은순", "기본순"],
        default="괴리율 낮은순",
        label_visibility="collapsed",
        key="summary_sort",
    ) or "괴리율 낮은순"

    if sort_option == "괴리율 낮은순":
        sorted_records = sorted(summary_records, key=lambda r: r["disparity"])
    elif sort_option == "괴리율 높은순":
        sorted_records = sorted(summary_records, key=lambda r: r["disparity"], reverse=True)
    else:
        sorted_records = sorted(summary_records, key=lambda r: r["order"])

    # 모바일 가로 폭 100% 안에 딱 맞는 6열 요약 표
    def _disp_cell(val):
        if not np.isfinite(val):
            return "<td>-</td>"
        cls = "val-neg" if val < 0 else "val-pos"
        return f'<td class="{cls}">{val:+.1f}%</td>'

    def _sigma_cell(val):
        if not np.isfinite(val):
            return "<td>-</td>"
        if abs(val) < 0.05:
            return "<td>0.0σ</td>"
        return f"<td>{val:+.1f}σ</td>"

    rows_html = "".join(
        (
            "<tr>"
            f"<td>{r['ticker']}</td>"
            f"<td>&#36;{r['close']:,.1f}</td>"
            f"{_disp_cell(r['disparity'])}"
            f"{_disp_cell(r['pit_disparity'])}"
            f"{_sigma_cell(r['band_z'])}"
            f"<td>{format_pe(r['forward_pe'])}</td>"
            "</tr>"
        )
        for r in sorted_records
    )
    summary_table_html = (
        '<div class="summary-table-wrap">'
        '<table class="summary-table">'
        "<thead><tr><th>종목</th><th>현재가</th><th>전체괴리</th><th>당시괴리</th><th>밴드위치</th><th>선행PER</th></tr></thead>"
        f"<tbody>{rows_html}</tbody>"
        "</table>"
        "</div>"
    )
    st.markdown(summary_table_html, unsafe_allow_html=True)
    st.caption("전체괴리/당시괴리는 현재 시점에서 동일한 누적 데이터를 쓰므로 값이 같으며, 과거 구간 차이는 상세 탭에서 확인할 수 있습니다. (ETF인 QQQ 선행PER은 Yahoo Finance 미제공)")

    missing_equity_pe = [r["ticker"] for r in summary_records if r["ticker"] != "QQQ" and r["forward_pe"] is None]
    if missing_equity_pe:
        if st.button("🔄 PER 정보 다시 불러오기", key="retry_pe_btn"):
            _get_pe_cache_v2().clear()
            st.rerun()
        if pe_errors:
            sample_ticker = next(iter(pe_errors))
            st.caption(f"일부 PER 조회가 일시적으로 제한되었습니다 ({sample_ticker}: {pe_errors[sample_ticker][:120]})")

    # 전체괴리(%) 가로 막대 차트 (표와 동일한 순서로 위->아래 배치)
    st.markdown("### 종목별 전체괴리 비교 (%)")
    bar_records = list(reversed(sorted_records))
    bar_tickers = [r["ticker"] for r in bar_records]
    bar_vals = [r["disparity"] for r in bar_records]
    bar_colors = ["#1E88E5" if v < 0 else "#F4511E" for v in bar_vals]
    bar_texts = [f"{v:+.1f}%" for v in bar_vals]

    min_v = min(bar_vals + [0.0])
    max_v = max(bar_vals + [0.0])
    span_v = max(max_v - min_v, 10.0)
    x_low = min_v - span_v * 0.28 if min_v < 0 else -span_v * 0.08
    x_high = max_v + span_v * 0.28 if max_v > 0 else span_v * 0.14

    bar_fig = go.Figure(
        go.Bar(
            x=bar_vals,
            y=bar_tickers,
            orientation="h",
            marker=dict(color=bar_colors),
            text=bar_texts,
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}: %{x:+.1f}%<extra></extra>",
        )
    )
    bar_fig.add_vline(x=0, line_width=1, line_color="#888888")
    bar_fig.update_xaxes(fixedrange=True, range=[x_low, x_high], ticksuffix="%")
    bar_fig.update_yaxes(fixedrange=True)
    bar_fig.update_layout(
        height=320,
        dragmode=False,
        margin=dict(l=8, r=12, t=12, b=16),
        showlegend=False,
        hoverlabel=dict(font_size=12),
    )
    st.plotly_chart(
        bar_fig,
        width="stretch",
        config={
            "displayModeBar": False,
            "scrollZoom": False,
            "doubleClick": False,
            "responsive": True,
        },
    )
    st.caption("파란색: 장기 추세선 아래(저평가 구간) · 주황/빨간색: 추세선 위(과열 구간)")

# ==============================================================================
# 탭 2: 개별 종목 상세
# ==============================================================================
with tab_detail:
    available_labels = list(stock_dfs.keys())
    selected_label = st.selectbox(
        "종목 선택",
        available_labels,
        format_func=lambda k: f"{k} ({STOCKS[k]['ticker']})",
        key="detail_stock",
    )
    cfg = STOCKS[selected_label]
    ticker = cfg["ticker"]
    df = stock_dfs[selected_label]
    trailing_pe, forward_pe = fundamentals_map.get(ticker, (None, None))

    first_date = df["Date"].iloc[0]
    latest = df.iloc[-1]
    latest_tnx = float(latest["TNX"]) if pd.notna(latest["TNX"]) else np.nan

    st.title(cfg["title"])
    st.caption(f"{first_date.year}년 {first_date.month}월부터 {latest['Date'].strftime('%Y년 %m월 %d일')}까지")
    st.subheader(f"최근 ${latest['Close']:.2f}, 추세선 ${latest['Trend']:.0f} 대비 {latest['Disparity']:+.1f}%")

    # 미국 10년물 금리 / 후행 PER / 선행 PER 카드
    m1, m2, m3 = st.columns(3)
    m1.metric("미국 10년물 금리", f"{latest_tnx:.2f}%" if np.isfinite(latest_tnx) else "미제공")
    m2.metric("후행 PER", format_pe(trailing_pe))
    m3.metric("선행 PER", format_pe(forward_pe))

    # 차트 기간 조회 버튼 (추세선 계산은 항상 전체 기간 기준 유지)
    range_option = st.segmented_control(
        "차트 기간 선택",
        ["전체", "10년", "5년", "3년", "1년"],
        default="전체",
        label_visibility="collapsed",
        key="chart_range",
    ) or "전체"

    range_years_map = {
        "전체": None,
        "10년": 10,
        "5년": 5,
        "3년": 3,
        "1년": 1,
    }
    years = range_years_map[range_option]
    if years is None:
        plot_df = df
    else:
        cutoff_date = latest["Date"] - pd.DateOffset(years=years)
        plot_df = df[df["Date"] >= cutoff_date]

    # 상단 주가(로그) + 하단 미국 10년물 금리 서브플롯
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.07,
        row_heights=[0.74, 0.26],
    )

    fig.add_trace(
        go.Scatter(x=plot_df["Date"], y=plot_df["Upper_2"], line=dict(width=0), showlegend=False, hoverinfo="skip"),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=plot_df["Date"], y=plot_df["Lower_2"],
            fill="tonexty", fillcolor="rgba(255, 165, 0, 0.12)",
            line=dict(width=0), name="±2σ", hoverinfo="skip",
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(x=plot_df["Date"], y=plot_df["Upper_1"], line=dict(width=0), showlegend=False, hoverinfo="skip"),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=plot_df["Date"], y=plot_df["Lower_1"],
            fill="tonexty", fillcolor="rgba(255, 165, 0, 0.25)",
            line=dict(width=0), name="±1σ", hoverinfo="skip",
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=plot_df["Date"], y=plot_df["Trend"],
            line=dict(color="#FF6B00", width=2),
            name="전체 추세",
            hovertemplate="$%{y:,.2f}<extra></extra>",
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=plot_df["Date"], y=plot_df["PIT_Trend"],
            line=dict(color="#E53935", width=2.4),
            name="당시 추세",
            customdata=plot_df["PIT_Disparity"],
            hovertemplate="$%{y:,.2f} (%{customdata:+.1f}%)<extra></extra>",
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=plot_df["Date"], y=plot_df["Close"],
            customdata=plot_df["Disparity"],
            line=dict(color="#1E88E5", width=2),
            name=f"{ticker} 종가",
            hovertemplate="$%{y:,.2f} (%{customdata:+.1f}%)<extra></extra>",
        ),
        row=1, col=1,
    )

    # 하단 서브플롯: 미국 10년물 국채금리 추이
    fig.add_trace(
        go.Scatter(
            x=plot_df["Date"], y=plot_df["TNX"],
            line=dict(color="#546E7A", width=1.6),
            fill="tozeroy", fillcolor="rgba(84, 110, 122, 0.12)",
            name="10Y 금리",
            hovertemplate="%{y:.2f}%<extra></extra>",
        ),
        row=2, col=1,
    )

    # 선택 구간 및 종목 가격 범위에 맞춘 로그 스케일 Y축 자동 생성
    y_candidates_min = [plot_df["Close"].min(), plot_df["Lower_2"].min()]
    y_candidates_max = [plot_df["Close"].max(), plot_df["Upper_2"].max()]
    pit_valid = plot_df["PIT_Trend"].dropna()
    if not pit_valid.empty:
        y_candidates_min.append(pit_valid.min())
        y_candidates_max.append(pit_valid.max())
    y_pad_low = min(y_candidates_min) * 0.90
    y_pad_high = max(y_candidates_max) * 1.10
    tick_vals, tick_text = compute_log_ticks(y_pad_low, y_pad_high, years)

    # X축 우측 소폭 여백 및 현재 추세선·밴드 숫자 라벨 배치
    x_start = plot_df["Date"].iloc[0]
    x_end = plot_df["Date"].iloc[-1]
    span_days = max((x_end - x_start).days, 1)
    x_pad = pd.Timedelta(days=max(2, int(span_days * 0.015)))

    right_labels = [
        (latest["Upper_2"], f"{latest['Upper_2']:.0f}", "#888888", False),
        (latest["Upper_1"], f"{latest['Upper_1']:.0f}", "#888888", False),
        (latest["Trend"], f"<b>{latest['Trend']:.0f}</b>", "#FF6B00", True),
        (latest["Lower_1"], f"{latest['Lower_1']:.0f}", "#888888", False),
        (latest["Lower_2"], f"{latest['Lower_2']:.0f}", "#888888", False),
    ]
    max_label_len = max(len(f"{val:.0f}") for val, _, _, _ in right_labels)
    right_margin = max(50, max_label_len * 10 + 18)

    for y_val, text, color, is_bold in right_labels:
        fig.add_annotation(
            x=1.01, xref="paper",
            y=np.log10(y_val), yref="y",
            text=text, showarrow=False,
            xanchor="left", yanchor="middle",
            font=dict(size=12 if is_bold else 11, color=color),
        )

    fig.update_xaxes(
        fixedrange=True,
        range=[x_start, x_end + x_pad],
        hoverformat="%Y-%m-%d",
    )
    fig.update_yaxes(
        type="log",
        fixedrange=True,
        range=[np.log10(y_pad_low), np.log10(y_pad_high)],
        tickvals=tick_vals,
        ticktext=tick_text,
        row=1, col=1,
    )
    tnx_valid = plot_df["TNX"].dropna()
    if not tnx_valid.empty:
        tnx_min = max(0.0, float(tnx_valid.min()) - 0.3)
        tnx_max = float(tnx_valid.max()) + 0.3
        fig.update_yaxes(fixedrange=True, range=[tnx_min, tnx_max], ticksuffix="%", row=2, col=1)
    else:
        fig.update_yaxes(fixedrange=True, ticksuffix="%", row=2, col=1)

    fig.update_layout(
        height=490,
        dragmode=False,
        margin=dict(l=8, r=right_margin, t=54, b=10),
        legend=dict(
            orientation="h",
            yanchor="bottom", y=1.02,
            xanchor="left", x=0,
            font=dict(size=11),
        ),
        hovermode="x unified",
        hoverlabel=dict(font_size=12),
    )
    st.plotly_chart(
        fig,
        width="stretch",
        config={
            "displayModeBar": False,
            "scrollZoom": False,
            "doubleClick": False,
            "responsive": True,
        },
    )
    st.caption("상단: USD 로그 스케일 (주황 실선=전체 추세, 빨간 실선=당시 시점 추세, 초기 504거래일 제외) · 하단: 미국 10년물 국채금리(%)")

    # 모바일 한 화면 5열 기간별 괴리율 표
    st.markdown("### 기간별 가격 및 추세선 괴리율")
    period_option = st.radio(
        "조회 기준 선택",
        ["연도별", "분기별", "월별"],
        horizontal=True,
        key="detail_period",
    )

    df_period = df.set_index("Date")
    if period_option == "연도별":
        resampled = df_period.resample("YE").last().sort_index(ascending=False)
        period_labels = resampled.index.strftime("%Y년")
    elif period_option == "분기별":
        resampled = df_period.resample("QE").last().sort_index(ascending=False)
        period_labels = [f"{d.strftime('%y')}년{(d.month - 1) // 3 + 1}Q" for d in resampled.index]
    else:
        resampled = df_period.resample("ME").last().sort_index(ascending=False)
        period_labels = resampled.index.strftime("%y.%m")

    table_df = pd.DataFrame({
        "기간": period_labels,
        "종가": [f"${v:,.1f}" for v in resampled["Close"]],
        "전체괴리": [f"{v:+.1f}%" for v in resampled["Disparity"]],
        "당시괴리": [f"{v:+.1f}%" if pd.notna(v) else "-" for v in resampled["PIT_Disparity"]],
        "10Y금리": [f"{v:.2f}%" if pd.notna(v) else "-" for v in resampled["TNX"]],
    })

    st.dataframe(
        table_df,
        hide_index=True,
        use_container_width=True,
        column_config={
            "기간": st.column_config.TextColumn("기간", width="small"),
            "종가": st.column_config.TextColumn("종가", width="small"),
            "전체괴리": st.column_config.TextColumn("전체괴리", width="small"),
            "당시괴리": st.column_config.TextColumn("당시괴리", width="small"),
            "10Y금리": st.column_config.TextColumn("10Y금리", width="small"),
        },
    )
