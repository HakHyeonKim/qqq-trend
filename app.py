import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go

st.set_page_config(page_title="장기추세선", layout="centered")

# 모바일 터치 스크롤 안정화 및 반응형 표 스타일
st.markdown(
    """
<style>
div[data-testid="stPlotlyChart"] .js-plotly-plot,
div[data-testid="stPlotlyChart"] .plotly .draglayer {
    touch-action: pan-y !important;
}
.mobile-table-wrap {
    width: 100%;
    max-height: 420px;
    overflow-y: auto;
    overflow-x: hidden;
    border: 1px solid rgba(128, 128, 128, 0.25);
    border-radius: 8px;
    -webkit-overflow-scrolling: touch;
}
.mobile-table {
    width: 100%;
    table-layout: fixed;
    border-collapse: separate;
    border-spacing: 0;
    font-size: 13px;
    font-variant-numeric: tabular-nums;
    margin: 0;
}
.mobile-table thead th {
    position: sticky;
    top: 0;
    z-index: 2;
    background-color: var(--secondary-background-color, #f0f2f6);
    color: var(--text-color, #111111);
    font-weight: 600;
    padding: 9px 6px;
    border-bottom: 1px solid rgba(128, 128, 128, 0.3);
    white-space: nowrap;
}
.mobile-table tbody td {
    padding: 8px 6px;
    border-bottom: 1px solid rgba(128, 128, 128, 0.14);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.mobile-table tbody tr:last-child td {
    border-bottom: none;
}
.mobile-table th:nth-child(1),
.mobile-table td:nth-child(1) {
    width: 32%;
    text-align: left;
    padding-left: 10px;
}
.mobile-table th:nth-child(2),
.mobile-table td:nth-child(2) {
    width: 23%;
    text-align: right;
}
.mobile-table th:nth-child(3),
.mobile-table td:nth-child(3) {
    width: 23%;
    text-align: right;
}
.mobile-table th:nth-child(4),
.mobile-table td:nth-child(4) {
    width: 22%;
    text-align: right;
    padding-right: 10px;
}
@media (max-width: 480px) {
    .mobile-table {
        font-size: 12.5px;
    }
    .mobile-table thead th,
    .mobile-table tbody td {
        padding-left: 4px;
        padding-right: 4px;
    }
    .mobile-table th:nth-child(1),
    .mobile-table td:nth-child(1) {
        padding-left: 8px;
    }
    .mobile-table th:nth-child(4),
    .mobile-table td:nth-child(4) {
        padding-right: 8px;
    }
}
</style>
""",
    unsafe_allow_html=True,
)

STOCKS = {
    "QQQ": {"ticker": "QQQ", "title": "QQQ 장기추세선", "name": "QQQ", "start": "2008-01-01"},
    "구글": {"ticker": "GOOGL", "title": "구글 (GOOGL) 장기추세선", "name": "GOOGL", "start": "2008-01-01"},
    "테슬라": {"ticker": "TSLA", "title": "테슬라 (TSLA) 장기추세선", "name": "TSLA", "start": "2008-01-01"},
    "메타": {"ticker": "META", "title": "메타 (META) 장기추세선", "name": "META", "start": "2008-01-01"},
    "마이크로소프트": {"ticker": "MSFT", "title": "마이크로소프트 (MSFT) 장기추세선", "name": "MSFT", "start": "2008-01-01"},
    "아마존": {"ticker": "AMZN", "title": "아마존 (AMZN) 장기추세선", "name": "AMZN", "start": "2008-01-01"},
    "애플": {"ticker": "AAPL", "title": "애플 (AAPL) 장기추세선", "name": "AAPL", "start": "2008-01-01"},
    "엔비디아": {"ticker": "NVDA", "title": "엔비디아 (NVDA) 장기추세선", "name": "NVDA", "start": "2008-01-01"},
}

@st.cache_data(ttl=3600 * 6)
def load_data(ticker: str, start: str):
    df = yf.download(ticker, start=start, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[['Close']].dropna().reset_index()
    df['Date'] = pd.to_datetime(df['Date'])
    return df

selected_stock = st.segmented_control(
    "종목 선택",
    list(STOCKS.keys()),
    default="QQQ",
    label_visibility="collapsed",
    key="stock_select",
) or "QQQ"
cfg = STOCKS[selected_stock]

df = load_data(cfg["ticker"], cfg["start"])

# 로그 선형 회귀 및 표준편차 밴드 계산
df['Days'] = (df['Date'] - df['Date'].min()).dt.days
df['Log_Close'] = np.log(df['Close'])

slope, intercept = np.polyfit(df['Days'], df['Log_Close'], 1)
df['Trend_Log'] = slope * df['Days'] + intercept
std_dev = (df['Log_Close'] - df['Trend_Log']).std()

df['Trend'] = np.exp(df['Trend_Log'])
df['Upper_1'] = np.exp(df['Trend_Log'] + std_dev)
df['Lower_1'] = np.exp(df['Trend_Log'] - std_dev)
df['Upper_2'] = np.exp(df['Trend_Log'] + 2 * std_dev)
df['Lower_2'] = np.exp(df['Trend_Log'] - 2 * std_dev)
df['Disparity'] = ((df['Close'] - df['Trend']) / df['Trend']) * 100

first_date = df['Date'].iloc[0]
latest = df.iloc[-1]
st.title(cfg["title"])
st.caption(f"{first_date.year}년 {first_date.month}월부터 {latest['Date'].strftime('%Y년 %m월 %d일')}까지")
st.subheader(f"최근 ${latest['Close']:.2f}, 추세선 ${latest['Trend']:.0f} 대비 {latest['Disparity']:+.1f}%")

# 차트 기간 선택 버튼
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
    cutoff_date = latest['Date'] - pd.DateOffset(years=years)
    plot_df = df[df['Date'] >= cutoff_date]

# 로그 스케일 차트 생성
fig = go.Figure()

fig.add_trace(go.Scatter(x=plot_df['Date'], y=plot_df['Upper_2'], line=dict(width=0), showlegend=False, hoverinfo='skip'))
fig.add_trace(go.Scatter(x=plot_df['Date'], y=plot_df['Lower_2'], fill='tonexty', fillcolor='rgba(255, 165, 0, 0.12)',
                         line=dict(width=0), name='±2σ', hoverinfo='skip'))

fig.add_trace(go.Scatter(x=plot_df['Date'], y=plot_df['Upper_1'], line=dict(width=0), showlegend=False, hoverinfo='skip'))
fig.add_trace(go.Scatter(x=plot_df['Date'], y=plot_df['Lower_1'], fill='tonexty', fillcolor='rgba(255, 165, 0, 0.25)',
                         line=dict(width=0), name='±1σ', hoverinfo='skip'))

fig.add_trace(go.Scatter(
    x=plot_df['Date'], y=plot_df['Trend'],
    line=dict(color='#FF6B00', width=2),
    name='추세선',
    hovertemplate='$%{y:,.2f}<extra></extra>',
))
fig.add_trace(go.Scatter(
    x=plot_df['Date'], y=plot_df['Close'],
    customdata=plot_df['Disparity'],
    line=dict(color='#1E88E5', width=2),
    name=f"{cfg['name']} 종가",
    hovertemplate='$%{y:,.2f} (%{customdata:+.1f}%)<extra></extra>',
))

# 선택 구간 및 종목 가격대에 맞춘 로그 스케일 Y축 범위 및 눈금 계산
y_min = min(plot_df['Close'].min(), plot_df['Lower_2'].min())
y_max = max(plot_df['Close'].max(), plot_df['Upper_2'].max())
y_pad_low = y_min * 0.90
y_pad_high = y_max * 1.10

all_candidate_ticks = [0.1, 0.2, 0.25, 0.5, 1, 2, 5, 10, 15, 20, 25, 30, 40, 50, 60, 75, 80, 100, 125, 150, 200, 250, 300, 400, 500, 600, 800, 1000, 1200, 1600, 2000, 3200]
if years is None or years >= 10:
    candidate_ticks = [0.1, 0.25, 0.5, 1, 2, 5, 10, 25, 50, 100, 200, 400, 800, 1600, 3200]
elif years >= 3:
    candidate_ticks = [0.25, 0.5, 1, 2, 5, 10, 15, 25, 50, 75, 100, 150, 200, 300, 400, 600, 800, 1200, 1600, 3200]
else:
    candidate_ticks = all_candidate_ticks

log_span = max(np.log10(y_pad_high) - np.log10(y_pad_low), 1e-6)
min_tick_gap = log_span * 0.11

def pick_ticks(candidates):
    selected = []
    for t in candidates:
        if y_pad_low <= t <= y_pad_high:
            if not selected or (np.log10(t) - np.log10(selected[-1])) >= min_tick_gap:
                selected.append(t)
    return selected

tick_vals = pick_ticks(candidate_ticks)
if len(tick_vals) < 3:
    tick_vals = pick_ticks(all_candidate_ticks)
tick_text = [f"{t:g}" for t in tick_vals]

# X축 끝단에 소폭 여백을 두고, 오른쪽 숫자 라벨이 잘리지 않도록 paper 좌표와 우측 여백 확보
x_start = plot_df['Date'].iloc[0]
x_end = plot_df['Date'].iloc[-1]
span_days = max((x_end - x_start).days, 1)
x_pad = pd.Timedelta(days=max(2, int(span_days * 0.015)))

right_labels = [
    (latest['Upper_2'], f"{latest['Upper_2']:.0f}", "#888888", False),
    (latest['Upper_1'], f"{latest['Upper_1']:.0f}", "#888888", False),
    (latest['Trend'],   f"<b>{latest['Trend']:.0f}</b>", "#FF6B00", True),
    (latest['Lower_1'], f"{latest['Lower_1']:.0f}", "#888888", False),
    (latest['Lower_2'], f"{latest['Lower_2']:.0f}", "#888888", False),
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
)
fig.update_layout(
    height=360,
    dragmode=False,
    margin=dict(l=8, r=right_margin, t=34, b=8),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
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
st.caption("USD, 로그 스케일. 오른쪽 숫자는 현재 시점의 추세선과 밴드 값입니다.")

# 연도별 / 분기별 / 월별 / 일별 괴리율 표 (모바일 가로 스크롤 없는 고정 헤더 테이블)
st.markdown("### 기간별 가격 및 추세선 괴리율")
period_option = st.radio("조회 기준 선택", ["연도별", "분기별", "월별", "일별"], horizontal=True)

df_period = df.set_index('Date')
if period_option == "연도별":
    resampled = df_period.resample('YE').last().sort_index(ascending=False)
    period_labels = resampled.index.strftime('%Y년')
elif period_option == "분기별":
    resampled = df_period.resample('QE').last().sort_index(ascending=False)
    period_labels = [f"{d.year}년 {(d.month - 1) // 3 + 1}분기" for d in resampled.index]
elif period_option == "월별":
    resampled = df_period.resample('ME').last().sort_index(ascending=False)
    period_labels = resampled.index.strftime('%Y년 %m월')
else:
    resampled = df_period.sort_index(ascending=False).head(250)
    period_labels = resampled.index.strftime('%Y.%m.%d')

rows_html = "".join(
    f"<tr><td>{label}</td><td>&#36;{close:,.1f}</td><td>&#36;{trend:,.1f}</td><td>{disp:+.1f}%</td></tr>"
    for label, close, trend, disp in zip(
        period_labels,
        resampled['Close'],
        resampled['Trend'],
        resampled['Disparity'],
    )
)
table_html = (
    '<div class="mobile-table-wrap">'
    '<table class="mobile-table">'
    '<thead><tr><th>기간</th><th>종가</th><th>추세선</th><th>괴리율</th></tr></thead>'
    f'<tbody>{rows_html}</tbody>'
    '</table>'
    '</div>'
)
st.markdown(table_html, unsafe_allow_html=True)

if period_option == "일별":
    st.caption("일별 데이터는 모바일 화면 속도를 위해 최근 250거래일(약 1년)을 표시합니다.")
