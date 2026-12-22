import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go

st.set_page_config(page_title="QQQ 장기추세선", layout="centered")

@st.cache_data(ttl=3600 * 6)
def load_data():
    df = yf.download("QQQ", start="2008-01-01", progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[['Close']].dropna().reset_index()
    df['Date'] = pd.to_datetime(df['Date'])
    return df

df = load_data()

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

latest = df.iloc[-1]
st.title("QQQ 장기추세선")
st.caption(f"2008년 1월부터 {latest['Date'].strftime('%Y년 %m월 %d일')}까지")
st.subheader(f"최근 ${latest['Close']:.2f}, 추세선 ${latest['Trend']:.0f} 대비 {latest['Disparity']:+.1f}%")

# 로그 스케일 차트 생성
fig = go.Figure()

fig.add_trace(go.Scatter(x=df['Date'], y=df['Upper_2'], line=dict(width=0), showlegend=False, hoverinfo='skip'))
fig.add_trace(go.Scatter(x=df['Date'], y=df['Lower_2'], fill='tonexty', fillcolor='rgba(255, 165, 0, 0.12)',
                         line=dict(width=0), name='±2σ', hoverinfo='skip'))

fig.add_trace(go.Scatter(x=df['Date'], y=df['Upper_1'], line=dict(width=0), showlegend=False, hoverinfo='skip'))
fig.add_trace(go.Scatter(x=df['Date'], y=df['Lower_1'], fill='tonexty', fillcolor='rgba(255, 165, 0, 0.25)',
                         line=dict(width=0), name='±1σ', hoverinfo='skip'))

fig.add_trace(go.Scatter(x=df['Date'], y=df['Trend'], line=dict(color='#FF6B00', width=2), name='추세선'))
fig.add_trace(go.Scatter(x=df['Date'], y=df['Close'], line=dict(color='#1E88E5', width=2), name='QQQ 종가'))

# 차트 오른쪽 끝 현재 시점 추세선/밴드 숫자 라벨 표시
right_labels = [
    (latest['Upper_2'], f"{latest['Upper_2']:.0f}", "#888888", False),
    (latest['Upper_1'], f"{latest['Upper_1']:.0f}", "#888888", False),
    (latest['Trend'],   f"<b>{latest['Trend']:.0f}</b>", "#111111", True),
    (latest['Lower_1'], f"{latest['Lower_1']:.0f}", "#888888", False),
    (latest['Lower_2'], f"{latest['Lower_2']:.0f}", "#888888", False),
]
for y_val, text, color, is_bold in right_labels:
    fig.add_annotation(
        x=latest['Date'], y=np.log10(y_val),
        text=text, showarrow=False, xanchor="left", xshift=6,
        font=dict(size=12 if is_bold else 11, color=color)
    )

fig.update_yaxes(type="log", tickvals=[25, 50, 100, 200, 400, 800], ticktext=["25", "50", "100", "200", "400", "800"])
fig.update_layout(
    margin=dict(l=10, r=45, t=30, b=10),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    hovermode="x unified"
)
st.plotly_chart(fig, width="stretch")
st.caption("USD, 로그 스케일. 오른쪽 숫자는 현재 시점의 추세선과 밴드 값입니다.")

# 연도별 / 분기별 / 월별 / 일별 괴리율 표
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
    resampled = df_period.sort_index(ascending=False)
    period_labels = resampled.index.strftime('%Y년 %m월 %d일')

table_df = resampled[['Close', 'Trend', 'Disparity']].copy()
table_df.insert(0, '기간', period_labels)
table_df.columns = ['기간', 'QQQ 종가 ($)', '추세선 가격 ($)', '괴리율 (%)']

st.dataframe(
    table_df.style.format({
        'QQQ 종가 ($)': '${:,.2f}',
        '추세선 가격 ($)': '${:,.2f}',
        '괴리율 (%)': '{:+.2f}%'
    }),
    width="stretch",
    hide_index=True,
    column_config={
        '기간': st.column_config.TextColumn('기간', width='medium')
    }
)