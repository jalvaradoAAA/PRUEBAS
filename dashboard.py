import os
import subprocess
import sys

import pandas as pd
import streamlit as st

BASE_DIR = os.path.dirname(__file__)
INSTR_FILE = os.path.join(BASE_DIR, 'instrumentos_chile.csv')
DATA_DIR = os.path.join(BASE_DIR, 'data')

st.set_page_config(layout='wide', page_title='IPSA Monitor')
st.title('IPSA Monitor — Resumen, predicciones e inflexiones')

if 'instruments' not in st.session_state:
    st.session_state.instruments = pd.read_csv(INSTR_FILE)

with st.sidebar:
    st.header('Acciones')
    if st.button('Actualizar datos'):
        st.info('Descargando precios...')
        subprocess.run([sys.executable, 'scripts/fetch_prices.py'], cwd=BASE_DIR, check=False)
        st.success('Descarga completada')
    if st.button('Entrenar modelos'):
        st.info('Entrenando modelos...')
        subprocess.run([sys.executable, 'scripts/model_predict.py'], cwd=BASE_DIR, check=False)
        st.success('Entrenamiento completado')

rows = []
for _, row in st.session_state.instruments.iterrows():
    symbol = str(row['symbol']).strip()
    data_path = os.path.join(DATA_DIR, f'{symbol}.csv')
    predictions_path = os.path.join(DATA_DIR, f'{symbol}_predictions.csv')

    last_close = None
    prob_up = None
    signal = 'sin datos'
    volatility_spike = False
    sharp_up = False
    sharp_down = False
    inflections = 0

    if os.path.exists(data_path):
        df = pd.read_csv(data_path, parse_dates=['Date'])
        if not df.empty:
            last_close = float(df['Close'].iloc[-1])

    if os.path.exists(predictions_path):
        pdf = pd.read_csv(predictions_path, parse_dates=['Date'])
        pdf = pdf.dropna(subset=['pred_prob_up'])
        if not pdf.empty:
            last_row = pdf.iloc[-1]
            prob_up = float(last_row['pred_prob_up'])
            signal = str(last_row['signal'])
            volatility_spike = bool(last_row.get('volatility_spike', False))
            sharp_up = bool(last_row.get('sharp_up', False))
            sharp_down = bool(last_row.get('sharp_down', False))
            inflections = int(pdf['inflection'].sum())

    rows.append({
        'symbol': symbol,
        'company': row['company_name'],
        'close': last_close,
        'prob_up': prob_up,
        'signal': signal,
        'volatilidad': volatility_spike,
        'subida_brusca': sharp_up,
        'bajada_brusca': sharp_down,
        'inflexiones': inflections,
    })

summary_df = pd.DataFrame(rows)
summary_df = summary_df.sort_values(by='prob_up', ascending=False).reset_index(drop=True)

st.metric('Instrumentos cargados', len(st.session_state.instruments))
st.metric('Con predicciones', int(summary_df['prob_up'].notna().sum()))

st.subheader('Resumen por instrumento')
st.dataframe(summary_df[['symbol', 'company', 'close', 'prob_up', 'signal', 'volatilidad', 'subida_brusca', 'bajada_brusca', 'inflexiones']])

st.markdown('---')
st.header('Detalle de símbolo')
sel = st.selectbox('Seleccionar símbolo', summary_df['symbol'].tolist())
if sel:
    row = summary_df[summary_df['symbol'] == sel].iloc[0]
    st.subheader(f"{row['symbol']} — {row['company']}")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric('Último cierre', f"{row['close']:.2f}" if pd.notna(row['close']) else 'N/D')
    col2.metric('Probabilidad de subida', f"{row['prob_up']:.0%}" if pd.notna(row['prob_up']) else 'N/D')
    col3.metric('Señal', row['signal'])
    col4.metric('Puntos de inflexión', row['inflexiones'])

    data_path = os.path.join(DATA_DIR, f'{sel}.csv')
    predictions_path = os.path.join(DATA_DIR, f'{sel}_predictions.csv')
    if os.path.exists(data_path):
        df = pd.read_csv(data_path, parse_dates=['Date'])
        st.line_chart(df.set_index('Date')['Close'])
    if os.path.exists(predictions_path):
        pdf = pd.read_csv(predictions_path, parse_dates=['Date'])
        pdf = pdf.dropna(subset=['pred_prob_up'])
        if not pdf.empty:
            st.line_chart(pdf.set_index('Date')[['pred_prob_up', 'vol21']])
            inf = pdf[pdf['inflection']]
            st.write('Puntos de inflexión detectados:', len(inf))
            if not inf.empty:
                st.dataframe(inf[['Date', 'Close', 'ret', 'vol21', 'signal']].tail(10))
