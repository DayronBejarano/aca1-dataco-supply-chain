import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ==============================================================================
# CONFIGURACIÓN DE PÁGINA
# ==============================================================================
st.set_page_config(
    page_title="Simulador ERP — Predicción de Retrasos Logísticos",
    page_icon="🚚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Estilos visuales limpios para presentación ejecutiva
st.markdown(
    """
    <style>
        .main-header {
            padding: 1rem 1.25rem;
            border-radius: 12px;
            background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 100%);
            color: #ffffff;
            margin-bottom: 1.25rem;
        }
        .main-header h1 {
            margin: 0;
            font-size: 1.75rem;
            color: #ffffff;
        }
        .main-header p {
            margin: 0.35rem 0 0 0;
            font-size: 0.95rem;
            color: #cbd5e1;
        }
        .risk-card-high {
            padding: 1rem;
            border-radius: 10px;
            border-left: 6px solid #dc2626;
            background-color: #fef2f2;
            color: #7f1d1d;
        }
        .risk-card-low {
            padding: 1rem;
            border-radius: 10px;
            border-left: 6px solid #16a34a;
            background-color: #f0fdf4;
            color: #14532d;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# Etiquetas amigables en español para las variables estándar de DataCo ERP + Logs
LABELS_ES = {
    "Type": "Método de Pago",
    "Days for shipment (scheduled)": "Días Programados de Envío",
    "Category Name": "Categoría de Producto",
    "Customer Country": "País del Cliente",
    "Customer Segment": "Segmento del Cliente",
    "Department Name": "Departamento",
    "Market": "Mercado Global",
    "Order Region": "Región de Destino",
    "Shipping Mode": "Modo de Envío",
    "Order Item Discount": "Descuento del Ítem (USD)",
    "Order Item Discount Rate": "Tasa de Descuento (0 a 1)",
    "Order Item Product Price": "Precio Unitario (USD)",
    "Order Item Profit Ratio": "Margen de Rentabilidad",
    "Order Item Quantity": "Cantidad de Unidades",
    "Sales": "Valor Total de Venta (USD)",
    "Product Price": "Precio de Catálogo (USD)",
    "order_month": "Mes del Pedido (1–12)",
    "order_dayofweek": "Día de la Semana (0=Lun, 6=Dom)",
    "order_hour": "Hora del Pedido (0–23)",
    "is_weekend": "Pedido en Fin de Semana (0=No, 1=Sí)",
    "discount_impact": "Impacto de Descuento (USD)",
    "web_total_clicks": "Clics Web del Producto (Logs)",
    "web_unique_ips": "Visitantes Únicos Web (Logs)",
    "web_avg_hour": "Hora Promedio de Visita Web",
    "is_high_demand_web": "Alta Demanda Web (0=No, 1=Sí)",
}

INTEGER_HINT_COLS = {
    "Days for shipment (scheduled)",
    "Order Item Quantity",
    "order_month",
    "order_dayofweek",
    "order_hour",
    "is_weekend",
    "is_high_demand_web",
    "web_total_clicks",
    "web_unique_ips",
}

PRIMARY_CAT_PRIORITY = [
    "Shipping Mode",
    "Market",
    "Order Region",
    "Customer Segment",
    "Type",
    "Category Name",
    "Department Name",
]

PRIMARY_NUM_PRIORITY = [
    "Days for shipment (scheduled)",
    "Sales",
    "Order Item Quantity",
    "Order Item Product Price",
    "Order Item Discount Rate",
    "web_total_clicks",
    "order_month",
    "order_dayofweek",
    "order_hour",
]


def resolve_artifact_path(filename: str):
    """Busca un artefacto tanto en ./artifacts/ como en el directorio raíz."""
    candidates = [Path("artifacts") / filename, Path(filename)]
    for path in candidates:
        if path.exists():
            return path
    return None


@st.cache_resource(show_spinner="Cargando modelos entrenados (ML Clásico + Red Neuronal)...")
def load_bundle():
    required_files = [
        "preprocessor.joblib",
        "model_lr.joblib",
        "model_lgbm.joblib",
        "model_mlp.keras",
        "metadata.json",
    ]
    resolved = {}
    missing = []
    for fname in required_files:
        p = resolve_artifact_path(fname)
        if p is None:
            missing.append(fname)
        else:
            resolved[fname] = p

    if missing:
        return None, missing

    import tensorflow as tf

    preprocessor = joblib.load(resolved["preprocessor.joblib"])
    model_lr = joblib.load(resolved["model_lr.joblib"])
    model_lgbm = joblib.load(resolved["model_lgbm.joblib"])
    model_mlp = tf.keras.models.load_model(resolved["model_mlp.keras"], compile=False)

    with open(resolved["metadata.json"], "r", encoding="utf-8") as f:
        metadata = json.load(f)

    metrics_path = resolve_artifact_path("metrics_summary.csv")
    metrics_df = pd.read_csv(metrics_path) if metrics_path is not None else None

    bundle = {
        "preprocessor": preprocessor,
        "model_lr": model_lr,
        "model_lgbm": model_lgbm,
        "model_mlp": model_mlp,
        "metadata": metadata,
        "metrics_df": metrics_df,
    }
    return bundle, []


def get_label(col_name: str) -> str:
    return LABELS_ES.get(col_name, col_name)


def build_input_widget(col: str, metadata: dict, is_cat: bool, key_prefix: str = "inp"):
    """Renderiza dinámicamente el control adecuado según metadata.json."""
    label = get_label(col)
    widget_key = f"{key_prefix}_{col}"

    if is_cat:
        options = metadata["cat_options"].get(col, [])
        if not options:
            return st.text_input(label, value="", key=widget_key)
        return st.selectbox(label, options=options, index=0, key=widget_key)

    default_val = float(metadata["num_defaults"].get(col, 0.0))
    bounds = metadata["num_ranges"].get(col, {"min": 0.0, "max": max(100.0, default_val * 2)})
    min_v = float(bounds.get("min", 0.0))
    max_v = float(bounds.get("max", default_val + 1.0))

    if min_v >= max_v:
        max_v = min_v + 1.0
    default_val = min(max(default_val, min_v), max_v)

    if col in INTEGER_HINT_COLS:
        return int(
            st.number_input(
                label,
                min_value=int(np.floor(min_v)),
                max_value=int(np.ceil(max_v)),
                value=int(round(default_val)),
                step=1,
                key=widget_key,
            )
        )

    step = 0.01 if (max_v - min_v) <= 5 else 1.0
    return float(
        st.number_input(
            label,
            min_value=min_v,
            max_value=max_v,
            value=round(default_val, 2),
            step=step,
            key=widget_key,
        )
    )


def predict_all_models(bundle: dict, input_df: pd.DataFrame) -> dict:
    """Transforma la orden y calcula la probabilidad de retraso en los 3 modelos."""
    X_proc = bundle["preprocessor"].transform(input_df).astype(np.float32)

    p_lr = float(bundle["model_lr"].predict_proba(X_proc)[0, 1])
    p_lgbm = float(bundle["model_lgbm"].predict_proba(X_proc)[0, 1])
    p_mlp = float(bundle["model_mlp"].predict(X_proc, verbose=0).ravel()[0])

    return {
        "Regresión Logística": p_lr,
        "LightGBM (Ensamble)": p_lgbm,
        "Red Neuronal (MLP)": p_mlp,
    }


def build_probability_chart(probs: dict, threshold: float) -> go.Figure:
    modelos = list(probs.keys())
    valores = [probs[m] * 100 for m in modelos]
    colores = ["#dc2626" if v >= threshold * 100 else "#16a34a" for v in valores]

    fig = go.Figure(
        go.Bar(
            x=valores,
            y=modelos,
            orientation="h",
            marker_color=colores,
            text=[f"{v:.1f}%" for v in valores],
            textposition="outside",
        )
    )
    fig.add_vline(
        x=threshold * 100,
        line_dash="dash",
        line_color="#1e293b",
        annotation_text=f"Umbral ({threshold * 100:.0f}%)",
        annotation_position="top right",
    )
    fig.update_layout(
        title="Probabilidad Estimada de Retraso por Modelo (%)",
        xaxis=dict(range=[0, 112], title="Probabilidad de Retraso (%)"),
        yaxis=dict(autorange="reversed"),
        height=310,
        margin=dict(l=20, r=30, t=50, b=30),
        template="plotly_white",
    )
    return fig


def build_metrics_chart(metrics_df: pd.DataFrame) -> go.Figure:
    metric_cols = [c for c in metrics_df.columns if c != "Modelo"]
    fig = go.Figure()
    palette = ["#2563eb", "#0d9488", "#7c3aed", "#ea580c", "#db2777"]

    for idx, col in enumerate(metric_cols):
        fig.add_trace(
            go.Bar(
                name=col,
                x=metrics_df["Modelo"],
                y=metrics_df[col],
                marker_color=palette[idx % len(palette)],
                text=[f"{v:.3f}" for v in metrics_df[col]],
                textposition="outside",
            )
        )

    fig.update_layout(
        barmode="group",
        title="Comparativa Cuantitativa de Desempeño (Conjunto de Prueba)",
        yaxis=dict(range=[0, 1.12], title="Puntaje (0 a 1)"),
        height=400,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        template="plotly_white",
    )
    return fig


# ==============================================================================
# ENCABEZADO PRINCIPAL
# ==============================================================================
st.markdown(
    """
    <div class="main-header">
        <h1>🚚 Sistema Predictivo de Riesgo de Retraso en Cadena de Suministro (ERP & SCM)</h1>
        <p>ACA N° 1 — Aprendizaje Automático & Redes Neuronales | Especialización en Inteligencia Artificial (CUN)</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Carga de modelos
bundle, missing_files = load_bundle()

if bundle is None:
    st.error(
        "No se encontraron todos los artefactos entrenados necesarios para ejecutar las predicciones."
    )
    st.write("**Archivos faltantes:**", ", ".join(f"`{f}`" for f in missing_files))
    st.info(
        "Descomprime `artifacts_streamlit.zip` (generado en la Celda 10 de Colab) y sube la carpeta "
        "`artifacts/` al mismo repositorio de GitHub donde se encuentra `app.py`."
    )
    st.stop()

metadata = bundle["metadata"]
num_cols = metadata["num_cols"]
cat_cols = metadata["cat_cols"]

# ==============================================================================
# BARRA LATERAL (CONFIGURACIÓN)
# ==============================================================================
with st.sidebar:
    st.header("⚙️ Control Operativo")
    threshold = st.slider(
        "Umbral de Alerta de Retraso",
        min_value=0.10,
        max_value=0.90,
        value=0.50,
        step=0.05,
        help="Si la probabilidad predicha supera este umbral, la orden se clasifica con Riesgo de Retraso.",
    )

    st.markdown("---")
    st.subheader("📌 Estado del Sistema")
    st.success("3 Modelos cargados en memoria")
    st.caption(
        f"• Variables numéricas: {len(num_cols)}\n"
        f"• Variables categóricas: {len(cat_cols)}\n"
        "• Fuente: DataCo ERP + Logs Web"
    )

    st.markdown("---")
    st.caption(
        "Tip para sustentación: cambia el **Modo de Envío** (por ejemplo, de *Standard Class* a "
        "*First Class* o *Second Class*) y observa la variación inmediata en los 3 modelos."
    )

# ==============================================================================
# PESTAÑAS PRINCIPALES
# ==============================================================================
tab_sim, tab_eval, tab_arch = st.tabs(
    [
        "🎯 Simulador de Riesgo en Vivo",
        "📊 Comparativa de los 3 Modelos",
        "🏗️ Arquitectura y Metodología",
    ]
)

# ------------------------------------------------------------------------------
# TAB 1: SIMULADOR INTERACTIVO
# ------------------------------------------------------------------------------
with tab_sim:
    st.subheader("Configuración de una Nueva Orden ERP")
    st.caption(
        "Ingresa los parámetros conocidos al momento de registrar el pedido (sin variables futuras / cero fuga de datos)."
    )

    ordered_cats = [c for c in PRIMARY_CAT_PRIORITY if c in cat_cols] + [
        c for c in cat_cols if c not in PRIMARY_CAT_PRIORITY
    ]
    ordered_nums = [c for c in PRIMARY_NUM_PRIORITY if c in num_cols] + [
        c for c in num_cols if c not in PRIMARY_NUM_PRIORITY
    ]

    main_cats = ordered_cats[:6]
    extra_cats = ordered_cats[6:]
    main_nums = ordered_nums[:6]
    extra_nums = ordered_nums[6:]

    user_inputs = {}

    col_left, col_right = st.columns(2, gap="large")
    with col_left:
        st.markdown("**1. Parámetros Logísticos y Comerciales**")
        for c in main_cats:
            user_inputs[c] = build_input_widget(c, metadata, is_cat=True)

    with col_right:
        st.markdown("**2. Métricas de la Orden y Demanda Digital**")
        for c in main_nums:
            user_inputs[c] = build_input_widget(c, metadata, is_cat=False)

    if extra_cats or extra_nums:
        with st.expander("Ajustar variables operativas adicionales (opcional)", expanded=False):
            ex_c1, ex_c2 = st.columns(2, gap="large")
            with ex_c1:
                for c in extra_cats:
                    user_inputs[c] = build_input_widget(c, metadata, is_cat=True)
            with ex_c2:
                for c in extra_nums:
                    user_inputs[c] = build_input_widget(c, metadata, is_cat=False)

    # Coherencia automática para variables derivadas si están presentes
    if (
        "discount_impact" in user_inputs
        and "Order Item Product Price" in user_inputs
        and "Order Item Discount Rate" in user_inputs
    ):
        user_inputs["discount_impact"] = (
            float(user_inputs["Order Item Product Price"])
            * float(user_inputs["Order Item Discount Rate"])
        )

    st.markdown("---")
    run_pred = st.button(
        "🚀 Ejecutar Predicción Comparativa (3 Modelos)",
        type="primary",
        use_container_width=True,
    )

    if run_pred or "last_probs" not in st.session_state:
        ordered_cols = num_cols + cat_cols
        input_df = pd.DataFrame([{c: user_inputs[c] for c in ordered_cols}])
        st.session_state["last_probs"] = predict_all_models(bundle, input_df)
        st.session_state["last_input_df"] = input_df

    probs = st.session_state["last_probs"]
    avg_prob = float(np.mean(list(probs.values())))
    votes_late = sum(1 for p in probs.values() if p >= threshold)

    # Tarjetas KPI para los 3 modelos
    k1, k2, k3 = st.columns(3)
    for col_widget, (nombre, prob) in zip([k1, k2, k3], probs.items()):
        is_late = prob >= threshold
        estado = "⚠️ Riesgo de Retraso" if is_late else "✅ Entrega a Tiempo"
        delta_txt = f"{(prob - threshold) * 100:+.1f} pp vs umbral"
        with col_widget:
            st.metric(
                label=nombre,
                value=f"{prob * 100:.1f}%",
                delta=delta_txt,
                delta_color="inverse" if is_late else "normal",
            )
            st.caption(estado)

    # Gráfico de probabilidades + Recomendación operativa
    g_col, rec_col = st.columns([1.35, 1.0], gap="large")
    with g_col:
        st.plotly_chart(build_probability_chart(probs, threshold), use_container_width=True)

    with rec_col:
        st.markdown("#### Decisión Operativa Recomendada")
        if votes_late >= 2:
            st.markdown(
                f"""
                <div class="risk-card-high">
                    <strong>ALERTA DE RETRASO ({votes_late}/3 modelos)</strong><br/>
                    Probabilidad promedio de consenso: <strong>{avg_prob * 100:.1f}%</strong>.<br/><br/>
                    <strong>Acciones sugeridas en ERP:</strong>
                    <ul>
                        <li>Priorizar alistamiento (picking/packing) en centro de distribución.</li>
                        <li>Evaluar cambio de transportadora o ajuste de ventana prometida al cliente.</li>
                        <li>Activar notificación proactiva para reducir reclamos en CRM.</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="risk-card-low">
                    <strong>OPERACIÓN NORMAL ({3 - votes_late}/3 modelos a tiempo)</strong><br/>
                    Probabilidad promedio de retraso: <strong>{avg_prob * 100:.1f}%</strong>.<br/><br/>
                    <strong>Acciones sugeridas en ERP:</strong>
                    <ul>
                        <li>Mantener flujo estándar de despacho programado.</li>
                        <li>No requiere escalamiento logístico ni sobrecosto de envío exprés.</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

# ------------------------------------------------------------------------------
# TAB 2: EVALUACIÓN COMPARATIVA
# ------------------------------------------------------------------------------
with tab_eval:
    st.subheader("Resultados Cuantitativos en el Conjunto de Prueba (20% Hold-out)")
    metrics_df = bundle["metrics_df"]

    if metrics_df is not None and not metrics_df.empty:
        best_row = metrics_df.sort_values(by="ROC-AUC", ascending=False).iloc[0]
        m1, m2, m3 = st.columns(3)
        m1.metric("Modelo Líder (ROC-AUC)", str(best_row["Modelo"]))
        m2.metric("Mejor ROC-AUC", f"{best_row['ROC-AUC']:.4f}")
        recall_col = next((c for c in metrics_df.columns if "Recall" in c), None)
        if recall_col:
            m3.metric("Recall en Retrasos", f"{best_row[recall_col]:.4f}")

        st.dataframe(
            metrics_df.style.format(
                {c: "{:.4f}" for c in metrics_df.columns if c != "Modelo"}
            ).highlight_max(
                subset=[c for c in metrics_df.columns if c != "Modelo"],
                color="#dbeafe",
            ),
            use_container_width=True,
            hide_index=True,
        )

        st.plotly_chart(build_metrics_chart(metrics_df), use_container_width=True)
    else:
        st.warning("No se encontró `metrics_summary.csv` en `artifacts/`.")

    # Imágenes exportadas del notebook (si fueron subidas)
    roc_img = resolve_artifact_path("comparativa_roc.png")
    cm_img = resolve_artifact_path("matrices_confusion.png")
    if roc_img or cm_img:
        st.markdown("#### Evidencia Gráfica Generada en Entrenamiento")
        img_c1, img_c2 = st.columns(2)
        if roc_img:
            with img_c1:
                st.image(str(roc_img), caption="Curvas ROC Comparativas", use_container_width=True)
        if cm_img:
            with img_c2:
                st.image(str(cm_img), caption="Matrices de Confusión", use_container_width=True)

    st.info(
        "**Interpretación de Negocio:** En operaciones de cadena de suministro, el **Recall** sobre la "
        "clase positiva (Retraso = 1) es la métrica crítica: cada falso negativo representa un pedido que "
        "llegará tarde sin alerta previa, generando penalizaciones SLA y pérdida de confianza del cliente."
    )

# ------------------------------------------------------------------------------
# TAB 3: ARQUITECTURA Y METODOLOGÍA
# ------------------------------------------------------------------------------
with tab_arch:
    st.subheader("Flujo Metodológico del Proyecto Integrador")
    st.markdown(
        """
        1. **Integración Multi-Fuente (ERP + Logs):** Cruce de órdenes transaccionales (`DataCoSupplyChainDataset.csv`,
           ~180K registros) con registros de tráfico web (`tokenized_access_logs.csv`, ~469K eventos) agregando métricas
           de demanda digital por producto.
        2. **Higiene de Datos y Prevención de *Data Leakage*:** Exclusión estricta de variables posteriores al despacho
           (`Days for shipping (real)`, `Delivery Status`, `shipping date`, `Order Status`) y datos PII del cliente.
        3. **Preprocesamiento Reproducible:** División estratificada 80/20 y `ColumnTransformer` con `StandardScaler`
           para variables numéricas y `OneHotEncoder(handle_unknown="ignore")` para variables categóricas.
        4. **Modelado Comparativo (3 Algoritmos):**
           * **Regresión Logística:** Modelo lineal clásico, rápido e interpretable como línea base.
           * **LightGBM:** Ensamble de árboles por *Gradient Boosting* optimizado para datos tabulares ERP.
           * **Red Neuronal MLP (Keras/TensorFlow):** Arquitectura profunda (`128 → 64 → 32 → 1`) con
             `BatchNormalization`, `Dropout` y `EarlyStopping`.
        5. **Despliegue Interactivo:** Interfaz en Streamlit conectada a los artefactos serializados para simulación
           de escenarios en tiempo real.
        """
    )
