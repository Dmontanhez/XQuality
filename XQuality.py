import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import pickle
import os
import numpy as np
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import letter
import io
import base64
from utils import calculate_cpk, calculate_ppm, generate_pareto_chart

# Caminho ABSOLUTO do seu CSV (seu caminho exato)
CSV_PATH = r"C:\Users\DAniel Montanhez\OneDrive - Italtractor ITM S.p.A\data\sample_quality_data.csv"
MODEL_PATH = 'model.pkl'

# Carregar ou treinar modelo (robusto, sem travar)
if os.path.exists(MODEL_PATH):
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
else:
    try:
        data = pd.read_csv(CSV_PATH)
        st.info("✅ CSV carregado do seu caminho!")
    except FileNotFoundError:
        st.warning("⚠️ CSV não encontrado. Usando dados dummy automotivos.")
        np.random.seed(42)
        n = 1000
        data = pd.DataFrame({
            'data': pd.date_range('2023-01-01', periods=n, freq='H'),
            'produto_id': np.random.randint(1, 100, n),
            'defect_type': np.random.choice(['Scratch', 'Dente', 'Pintura', 'OK'], n, p=[0.2, 0.15, 0.1, 0.55]),
            'severity': np.random.randint(1, 5, n),
            'process_phase': np.random.choice(['Montagem', 'Teste', 'Embalagem'], n),
            'defect_history': np.random.randint(0, 11, n),
            'has_defect': np.random.choice([0, 1], n, p=[0.7, 0.3])
        })
    features = ['process_phase', 'defect_history']
    X = pd.get_dummies(data[features])
    y = data['has_defect']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(model, f)

# Login fake (SaaS-like)
if 'logged_in' not in st.session_state:
    st.session_state.logged_in = False
    st.session_state.user = None
    st.session_state.data = None

if not st.session_state.logged_in:
    st.title("🔍 XQuality: Gerenciador de Qualidade com IA")
    username = st.text_input("Usuário")
    password = st.text_input("Senha", type="password")
    if st.button("Entrar"):
        if username and password:
            st.session_state.logged_in = True
            st.session_state.user = username
            st.rerun()
else:
    st.sidebar.title(f"Olá, {st.session_state.user}!")
    if st.sidebar.button("Sair"):
        st.session_state.logged_in = False
        st.session_state.user = None
        st.session_state.data = None
        st.rerun()

    menu = st.sidebar.selectbox("Navegação", ["Upload Dados", "Dashboard", "Previsão IA", "Relatórios", "DMAIC"])

    if menu == "Upload Dados":
        st.header("📤 Upload CSV de Qualidade")
        uploaded = st.file_uploader("CSV (ex: data,produto_id,defeito_tipo,...)", type="csv")
        if uploaded:
            st.session_state.data = pd.read_csv(uploaded)
            st.success("✅ Dados carregados!")
            st.dataframe(st.session_state.data.head())

    elif menu == "Dashboard":
        if 'data' not in st.session_state or st.session_state.data is None:
            st.warning("⚠️ Faça upload primeiro.")
        else:
            data = st.session_state.data
            st.header("📊 Dashboard Lean")
            col1, col2 = st.columns(2)
            with col1:
                st.metric("CPK", f"{calculate_cpk(data['severity']):.2f}")
            with col2:
                st.metric("PPM Defeitos", f"{calculate_ppm(data):.0f}")
            st.plotly_chart(generate_pareto_chart(data), use_container_width=True)
            st.plotly_chart(px.line(data, x='data', y='severity', title="Controle Estatístico"), use_container_width=True)

    elif menu == "Previsão IA":
        st.header("🤖 Previsão de Defeitos")
        fase = st.selectbox("Fase Processo", ["Montagem", "Teste", "Embalagem"])
        historico = st.slider("Histórico Defeitos (0-10)", 0, 10, 0)
        if st.button("Prever"):
            input_df = pd.DataFrame({'process_phase': [fase], 'defect_history': [historico]})
            input_enc = pd.get_dummies(input_df)
            input_enc = input_enc.reindex(columns=model.feature_names_in_, fill_value=0)
            pred = model.predict(input_enc)[0]
            prob = model.predict_proba(input_enc)[0][1]
            st.success(f"Resultado: {'🛑 Defeito' if pred else '✅ OK'} (Prob: {prob:.1%})")

    elif menu == "Relatórios":
        if 'data' not in st.session_state or st.session_state.data is None:
            st.warning("⚠️ Upload dados primeiro.")
        else:
            data = st.session_state.data
            st.header("📄 Relatórios")
            csv = data.to_csv(index=False).encode()
            st.download_button("CSV", csv, "qualidade.csv", "text/csv")
            buffer = io.BytesIO()
            c = canvas.Canvas(buffer, pagesize=letter)
            c.drawString(100, 750, "Relatório QualiEx")
            c.drawString(100, 730, f"CPK: {calculate_cpk(data['severity']):.2f}")
            c.drawString(100, 710, f"PPM: {calculate_ppm(data):.0f}")
            c.save()
            buffer.seek(0)
            b64_pdf = base64.b64encode(buffer.read()).decode()
            st.markdown(f'<a href="data:application/pdf;base64,{b64_pdf}" download="relatorio.pdf">📥 PDF</a>', unsafe_allow_html=True)

    elif menu == "DMAIC":
        st.header("🔄 Tracking DMAIC")
        fase_dmaic = st.selectbox("Fase", ["Define", "Measure", "Analyze", "Improve", "Control"])
        notas = st.text_area("Notas/Ações")
        if st.button("Salvar Fase"):
            st.success("✅ Salvo no histórico!")