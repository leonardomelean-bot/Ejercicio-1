import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

# Configuración de la página
st.set_page_config(page_title="Simulador de Emergencias Médicas", layout="wide")

# --- FUNCIONES DE CÁLCULO TEÓRICO M/M/1 ---
def calcular_metricas_teoricas(lam, mu, t_umbral, k_prob):
    rho = lam / mu
    if rho >= 1:
        return None
    
    p0 = 1 - rho
    L = lam / (mu - lam)
    Lq = (lam**2) / (mu * (mu - lam))
    W = 1 / (mu - lam)
    Wq = lam / (mu * (mu - lam))
    
    # Probabilidades específicas
    p_n_mayor_k = rho**(k_prob)
    p_espera_mayor_t = rho * np.exp(-mu * (1 - rho) * (t_umbral / 60))
    
    return {
        "Utilización (rho)": rho,
        "P0": p0,
        "L": L,
        "Lq": Lq,
        "W (min)": W * 60,
        "Wq (min)": Wq * 60,
        f"P(n >= {k_prob})": p_n_mayor_k,
        f"P(Wq > {t_umbral} min)": p_espera_mayor_t
    }

# --- SIMULACIÓN MONTE CARLO ---
def simular_evento_discreto(lam, mu, n_pedidos):
    # Tiempos de llegada y servicio exponenciales
    t_entre_llegadas = np.random.exponential(1/lam, n_pedidos)
    t_llegadas = np.cumsum(t_entre_llegadas)
    t_servicios = np.random.exponential(1/mu, n_pedidos)
    
    t_inicio_servicio = np.zeros(n_pedidos)
    t_fin_servicio = np.zeros(n_pedidos)
    t_espera_cola = np.zeros(n_pedidos)
    t_sistema = np.zeros(n_pedidos)
    
    for i in range(n_pedidos):
        if i == 0:
            t_inicio_servicio[i] = t_llegadas[i]
        else:
            t_inicio_servicio[i] = max(t_llegadas[i], t_fin_servicio[i-1])
        
        t_espera_cola[i] = t_inicio_servicio[i] - t_llegadas[i]
        t_fin_servicio[i] = t_inicio_servicio[i] + t_servicios[i]
        t_sistema[i] = t_fin_servicio[i] - t_llegadas[i]
        
    return {
        "Wq_sim": np.mean(t_espera_cola) * 60,
        "W_sim": np.mean(t_sistema) * 60
    }

# --- INTERFAZ DE USUARIO ---
st.title("🚑 Centro de Atención de Emergencias - Análisis M/M/1")
st.markdown("Evaluación integrada de capacidad operativa según parámetros del sistema.")

with st.sidebar:
    st.header("Configuración de Parámetros")
    lam = st.number_input("Tasa de llegada (λ) [llamadas/hora]", value=18.0, step=1.0)
    mu = st.number_input("Tasa de servicio (μ) [llamadas/hora]", value=24.0, step=1.0)
    t_umbral = st.number_input("Umbral de espera crítico (min)", value=8.0)
    k_prob = st.number_input("Número de llamadas para P(n >= k)", value=4)
    n_sim = st.slider("Número de pedidos para simulación", 100, 5000, 1000)
    seed = st.number_input("Semilla aleatoria", value=42)

np.random.seed(int(seed))
teorico = calcular_metricas_teoricas(lam, mu, t_umbral, k_prob)

if teorico:
    # 1. Indicadores principales (Métricas clave del sistema)
    cols = st.columns(4)
    cols[0].metric("Utilización (ρ)", f"{teorico['Utilización (rho)']:.2%}")
    cols[1].metric("Espera Cola (Wq)", f"{teorico['Wq (min)']:.2f} min")
    cols[2].metric("En Sistema (L)", f"{teorico['L']:.2f} llamadas")
    cols[3].metric("P(Wq > umbral)", f"{teorico[f'P(Wq > {t_umbral} min)']:.2%}")

    if teorico["Utilización (rho)"] > 0.85:
        st.warning("⚠️ ALERTA: Utilización crítica. El sistema presenta inestabilidad operativa.")

    # 2. Comparación Teoría vs Simulación
    st.subheader("📊 Comparación: Resultados Teóricos vs. Simulación")
    sim = simular_evento_discreto(lam, mu, n_sim)
    
    df_comp = pd.DataFrame({
        "Métrica": ["Espera en Cola (min)", "Tiempo en Sistema (min)"],
        "Modelo Teórico": [teorico["Wq (min)"], teorico["W (min)"]],
        "Simulación": [sim["Wq_sim"], sim["W_sim"]]
    })
    st.table(df_comp)

    # 3. Visualizaciones obligatorias
    col_left, col_right = st.columns(2)
    
    with col_left:
        # Curva de probabilidad Pn
        n_range = np.arange(0, 15)
        pn = [(1 - teorico['Utilización (rho)']) * (teorico['Utilización (rho)']**n) for n in n_range]
        fig_pn = px.bar(x=n_range, y=pn, title="Distribución de Probabilidad de Estados (Pn)",
                        labels={'x': 'Número de llamadas (n)', 'y': 'P(n)'}, color_discrete_sequence=['#ef553b'])
        st.plotly_chart(fig_pn)

    with col_right:
        # Gráfico de indicadores L y Lq
        fig_l = go.Figure(data=[
            go.Bar(name='En Sistema (L)', x=['Promedio Sistema'], y=[teorico['L']]),
            go.Bar(name='En Cola (Lq)', x=['Promedio Cola'], y=[teorico['Lq']])
        ])
        fig_l.update_layout(title="Llamadas Promedio en el Tiempo")
        st.plotly_chart(fig_l)

    # 4. Conclusiones automáticas en lenguaje técnico
    st.subheader("📝 Interpretación y Recomendación")
    prob_critica = teorico[f'P(Wq > {t_umbral} min)']
    recomendacion = "evaluar la incorporación de un segundo operador" if teorico['Utilización (rho)'] > 0.7 else "mantener la configuración actual"
    
    st.info(f"Análisis Técnico: El sistema tiene una probabilidad del {prob_critica:.2%} de que las llamadas esperen más de {t_umbral} minutos en cola. "
            f"Bajo una utilización del {teorico['Utilización (rho)']:.1%}, la recomendación técnica es {recomendacion}.")

else:
    st.error("🚨 Error: Tasa de llegada superior o igual a la de servicio. El sistema no es estable.")