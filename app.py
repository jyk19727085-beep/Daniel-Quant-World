import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime, timedelta
import pandas_datareader.data as web

# ==========================================
# 1. 시스템 설정 (Streamlit UI/UX)
# ==========================================
st.set_page_config(page_title="Quant Radar Terminal", layout="wide", page_icon="🎯")

st.title("🎯 Quant Radar Terminal")
st.markdown("**Daniel's 5-Factor Macro & Seasonality Engine** | Data Source: Yahoo Finance, FRED")

# ==========================================
# 2. 무결성(0% Error) 데이터 수집 모듈 (캐싱 적용)
# ==========================================
@st.cache_data(ttl=3600) # 1시간 단위 캐싱으로 API 호출 제한 방어
def fetch_and_clean_data():
    end_date = datetime.today()
    start_date = end_date - timedelta(days=365 * 3) # 최근 3년 데이터
    
    df = pd.DataFrame()
    
    # 2-1. 야후 파이낸스 데이터 수집 (개별 호출로 API 변경 구조 에러 방어)
    tickers = {
        'SP500': '^GSPC', 
        'KOSPI': '^KS11', 
        'SOX': '^SOX', 
        'VIX': '^VIX'
    }
    
    for name, ticker in tickers.items():
        try:
            temp_df = yf.Ticker(ticker).history(start=start_date, end=end_date)['Close']
            temp_df.name = name
            # 중요: 타임존 정보 제거 (KST, EST 충돌 방지)
            temp_df.index = temp_df.index.tz_localize(None)
            df = pd.concat([df, temp_df], axis=1)
        except Exception as e:
            st.error(f"{name} 데이터 수집 오류: {e}")
            
    # 2-2. FRED 장단기 금리차 (10Y-2Y) 수집
    try:
        fred_data = web.DataReader('T10Y2Y', 'fred', start_date, end_date)
        fred_data.index = fred_data.index.tz_localize(None)
        df = pd.merge(df, fred_data, left_index=True, right_index=True, how='outer')
    except Exception as e:
        st.warning(f"FRED 금리 데이터 지연. 일부 지표가 생략될 수 있습니다. (사유: {e})")
        df['T10Y2Y'] = np.nan
        
    # 2-3. 데이터 결측치 보정 (KOSPI/US 휴장일 차이로 인한 NaN 완벽 해결)
    # 직전 영업일 데이터로 채우고, 그래도 남는 최상단 NaN은 삭제 (0% 계산 오류 보장)
    df = df.ffill().dropna()
    
    return df

# 데이터 로드
with st.spinner('안전한 글로벌 매크로 데이터를 동기화 중입니다...'):
    market_data = fetch_and_clean_data()

# ==========================================
# 3. 퀀트 시그널 알고리즘 계산
# ==========================================
if not market_data.empty:
    # ① 기술적 모멘텀 계산
    market_data['SMA_50'] = market_data['SP500'].rolling(window=50).mean()
    market_data['SMA_200'] = market_data['SP500'].rolling(window=200).mean()
    market_data['Golden_Cross'] = market_data['SMA_50'] > market_data['SMA_200']
    
    # ② VIX 기반 자체 공포탐욕 지수 산출 (스크래핑 에러 원천 차단)
    # VIX 35 이상 = 공포 0, VIX 12 이하 = 탐욕 100으로 역산
    market_data['Fear_Greed_Proxy'] = 100 - ((market_data['VIX'] - 12) / (35 - 12) * 100)
    market_data['Fear_Greed_Proxy'] = market_data['Fear_Greed_Proxy'].clip(0, 100) # 0~100 제한
    
    # ③ 코스피-SOX 20일 롤링 상관계수
    market_data['KOSPI_SOX_Corr'] = market_data['KOSPI'].rolling(window=20).corr(market_data['SOX'])
    
    # 현재(최신) 상태 추출
    latest = market_data.iloc[-1]
    current_month = latest.name.month
    
    # ==========================================
    # 4. 레이더 신호 판별 로직
    # ==========================================
    signals = {
        'momentum': {'status': 'HOLD', 'color': 'yellow'},
        'yield_curve': {'status': 'NORMAL', 'color': 'green'},
        'correlation': {'status': 'TRACKING', 'color': 'green'},
        'contrarian': {'status': 'INACTIVE', 'color': 'gray'},
        'overheat': {'status': 'NORMAL', 'color': 'gray'}
    }
    
    # 모멘텀 판단
    if latest['Golden_Cross'] and latest['Fear_Greed_Proxy'] >= 50:
        signals['momentum'] = {'status': 'BULLISH', 'color': 'green'}
        
    # 금리차 판단 (0 상향 돌파 = 역전 해소 및 스티프닝 시작)
    if latest['T10Y2Y'] > 0 and market_data.iloc[-5]['T10Y2Y'] <= 0:
        signals['yield_curve'] = {'status': 'WARNING (Steepening)', 'color': 'red'}
        
    # 상관관계 붕괴 판단
    if latest['KOSPI_SOX_Corr'] <= 0.70:
        signals['correlation'] = {'status': 'BROKEN', 'color': 'red'}
        
    # 역발상 매수 (9~10월 + Extreme Fear <= 20)
    if current_month in [9, 10] and latest['Fear_Greed_Proxy'] <= 20:
        signals['contrarian'] = {'status': 'BUY (Extreme Fear)', 'color': 'blue'}
        
    # 과열 매도 방어 (4~5월 + Extreme Greed >= 80)
    if current_month in [4, 5] and latest['Fear_Greed_Proxy'] >= 80:
        signals['overheat'] = {'status': 'SELL IN MAY (Alert)', 'color': 'red'}
    elif current_month in [5, 6, 7, 8, 9, 10]:
         signals['overheat'] = {'status': 'WEAK SEASON (Defense)', 'color': 'orange'}

    # ==========================================
    # 5. UI 대시보드 렌더링
    # ==========================================
    st.markdown(f"**업데이트 시간:** `{latest.name.strftime('%Y-%m-%d %H:%M')}` 기준 최신 종가")
    
    # 메트릭 카드
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.metric(label="① 모멘텀 (S&P500 골든크로스)", value=signals['momentum']['status'], 
                  delta="F&G: {:.1f}".format(latest['Fear_Greed_Proxy']))
    with col2:
        st.metric(label="② 국채 스프레드 (10Y-2Y)", value=f"{latest['T10Y2Y']:.2f}%", 
                  delta=signals['yield_curve']['status'], delta_color="inverse")
    with col3:
        st.metric(label="③ 상관관계 (KOSPI & SOX)", value=f"{latest['KOSPI_SOX_Corr']:.2f}", 
                  delta=signals['correlation']['status'])
    with col4:
        st.metric(label="④ 역발상 매수", value=signals['contrarian']['status'], 
                  delta=f"Month: {current_month}월")
    with col5:
        st.metric(label="⑤ 과열 매도/방어", value=signals['overheat']['status'], 
                  delta=f"Seasonality Check")

    st.divider()

    # ==========================================
    # 6. 인터랙티브 차트 (Plotly)
    # ==========================================
    col_chart1, col_chart2 = st.columns(2)
    
    with col_chart1:
        st.subheader("📊 S&P 500 추세 및 모멘텀")
        fig1 = go.Figure()
        fig1.add_trace(go.Scatter(x=market_data.index, y=market_data['SP500'], name='S&P 500', line=dict(color='#3b82f6', width=2)))
        fig1.add_trace(go.Scatter(x=market_data.index, y=market_data['SMA_50'], name='50일 이동평균', line=dict(color='#10b981', width=1, dash='dot')))
        fig1.add_trace(go.Scatter(x=market_data.index, y=market_data['SMA_200'], name='200일 이동평균', line=dict(color='#ef4444', width=1, dash='dot')))
        fig1.update_layout(template='plotly_dark', margin=dict(l=0, r=0, t=30, b=0), height=350)
        st.plotly_chart(fig1, use_container_width=True)

    with col_chart2:
        st.subheader("📉 코스피-반도체 상관계수 & 10Y-2Y 스프레드")
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=market_data.index, y=market_data['KOSPI_SOX_Corr'], name='KS11-SOX 상관계수', line=dict(color='#8b5cf6', width=2)))
        fig2.add_trace(go.Scatter(x=market_data.index, y=market_data['T10Y2Y'], name='10Y-2Y 금리차(%)', yaxis='y2', line=dict(color='#f59e0b', width=2)))
        
        # y축 2개 레이아웃
        fig2.update_layout(
            template='plotly_dark',
            margin=dict(l=0, r=0, t=30, b=0),
            height=350,
            yaxis2=dict(overlaying='y', side='right', showgrid=False),
            shapes=[dict(type='line', x0=market_data.index[0], x1=market_data.index[-1], y0=0.7, y1=0.7, line=dict(color='red', width=1, dash='dash'))] # 상관계수 기준선
        )
        st.plotly_chart(fig2, use_container_width=True)

    # ==========================================
    # 7. 데이터 다운로드 (로컬 봇 연동용)
    # ==========================================
    st.subheader("📥 백테스팅/봇 연동용 정제 데이터 추출 (0% Error 처리 완료)")
    csv = market_data.to_csv().encode('utf-8')
    st.download_button(
        label="정제된 타임시리즈 데이터 다운로드 (CSV)",
        data=csv,
        file_name='quant_radar_cleaned_data.csv',
        mime='text/csv',
    )
    
    with st.expander("데이터 프레임 미리보기 (최근 10일)"):
        st.dataframe(market_data.tail(10))

else:
    st.error("데이터를 불러오지 못했습니다. 네트워크 상태를 확인해주세요.")