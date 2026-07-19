from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ==========================================================
# CONFIGURACIÓN GENERAL
# ==========================================================
st.set_page_config(
    page_title="Customer Retention Intelligence",
    page_icon=None,
    layout="wide",
)

# Paleta semántica: gris = contexto, azul = análisis, rojo = churn/riesgo.
COLORS = {
    "text": "#17212B",
    "muted": "#6B7280",
    "grid": "#E5E7EB",
    "light": "#F4F6F8",
    "existing": "#A6ADB4",
    "risk": "#B23A3A",
    "primary": "#315F86",
    "primary_light": "#8FA9BD",
    "white": "#FFFFFF",
}

STATUS_ORDER = ["Cliente actual", "Cliente que canceló"]
STATUS_COLORS = {
    "Cliente actual": COLORS["existing"],
    "Cliente que canceló": COLORS["risk"],
}

INCOME_ORDER = [
    "Less than $40K",
    "$40K - $60K",
    "$60K - $80K",
    "$80K - $120K",
    "$120K +",
    "Unknown",
]

EDUCATION_ORDER = [
    "Uneducated",
    "High School",
    "College",
    "Graduate",
    "Post-Graduate",
    "Doctorate",
    "Unknown",
]

CARD_ORDER = ["Blue", "Silver", "Gold", "Platinum"]
RISK_ORDER = ["Bajo", "Medio", "Alto"]

BEHAVIOR_VARS = {
    "Total_Trans_Ct": "Frecuencia transaccional",
    "Total_Ct_Chng_Q4_Q1": "Cambio reciente en frecuencia",
    "Total_Revolving_Bal": "Saldo revolvente",
    "Avg_Utilization_Ratio": "Utilización del crédito",
    "Total_Trans_Amt": "Monto transaccionado",
    "Contacts_Count_12_mon": "Contactos con el banco",
    "Months_Inactive_12_mon": "Meses de inactividad",
    "Total_Relationship_Count": "Productos/relaciones",
    "Total_Amt_Chng_Q4_Q1": "Cambio reciente en monto",
}

DEMOGRAPHIC_VARS = {
    "Customer_Age": ("Edad", "numeric"),
    "Dependent_count": ("Dependientes", "numeric"),
    "Income_Category": ("Ingresos", "categorical"),
    "Education_Level": ("Educación", "categorical"),
    "Marital_Status": ("Estado civil", "categorical"),
    "Gender": ("Género", "categorical"),
}

DEMOGRAPHIC_LABELS = {
    "Income_Category": "Ingresos",
    "Education_Level": "Educación",
    "Marital_Status": "Estado civil",
    "Gender": "Género",
    "Age_Band": "Edad",
}

st.markdown(
    f"""
    <style>
        .stApp {{ background-color: {COLORS['white']}; color: {COLORS['text']}; }}
        .block-container {{ padding-top: 1.6rem; padding-bottom: 2.5rem; max-width: 1450px; }}
        h1, h2, h3, h4 {{ color: {COLORS['text']}; letter-spacing: -0.02em; }}
        [data-testid="stMetricLabel"] {{ color: {COLORS['muted']}; }}
        [data-testid="stMetricValue"] {{ color: {COLORS['text']}; }}
        [data-testid="stSidebar"] {{ background-color: #FAFAFA; }}
        .executive-note {{
            border-left: 3px solid {COLORS['primary']};
            padding: 0.15rem 0 0.15rem 1rem;
            margin: 0.35rem 0 1.1rem 0;
            color: {COLORS['text']};
        }}
        .risk-note {{
            border-left: 3px solid {COLORS['risk']};
            padding: 0.15rem 0 0.15rem 1rem;
            margin: 0.35rem 0 1.1rem 0;
            color: {COLORS['text']};
        }}
        .evidence-line {{ color: {COLORS['muted']}; font-size: 0.93rem; margin-top: -0.35rem; margin-bottom: 0.55rem; }}
        .small-note {{ color: {COLORS['muted']}; font-size: 0.88rem; }}
        hr {{ border: none; border-top: 1px solid {COLORS['grid']}; margin: 1.15rem 0; }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ==========================================================
# CARGA, LIMPIEZA Y TRANSFORMACIONES
# ==========================================================
@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
    """Carga el CSV original y aplica solo transformaciones justificadas."""
    data_path = Path(__file__).resolve().parent / "BankChurners.csv"
    if not data_path.exists():
        raise FileNotFoundError(
            "No se encontró BankChurners.csv. Coloca el archivo en la misma carpeta que app.py."
        )

    data = pd.read_csv(data_path)

    required = {
        "CLIENTNUM",
        "Attrition_Flag",
        "Customer_Age",
        "Gender",
        "Dependent_count",
        "Education_Level",
        "Marital_Status",
        "Income_Category",
        "Card_Category",
        "Total_Relationship_Count",
        "Months_Inactive_12_mon",
        "Contacts_Count_12_mon",
        "Credit_Limit",
        "Total_Revolving_Bal",
        "Total_Amt_Chng_Q4_Q1",
        "Total_Trans_Amt",
        "Total_Trans_Ct",
        "Total_Ct_Chng_Q4_Q1",
        "Avg_Utilization_Ratio",
    }
    missing = sorted(required.difference(data.columns))
    if missing:
        raise ValueError(f"Faltan columnas requeridas: {', '.join(missing)}")

    # Elimina probabilidades de un modelo Naive Bayes previo: no son variables operativas
    # y su uso introduciría fuga de información en un análisis de negocio sobre churn.
    model_output_cols = [c for c in data.columns if c.startswith("Naive_Bayes_Classifier_")]
    data = data.drop(columns=model_output_cols, errors="ignore")

    # Elimina duplicados exactos si existieran. En el archivo original auditado no existen.
    data = data.drop_duplicates().copy()

    # Convierte Attrition_Flag en indicador binario para calcular tasas de churn.
    data["Churn"] = (data["Attrition_Flag"] == "Attrited Customer").astype(int)

    # Crea etiquetas ejecutivas en español para mostrar el estado del cliente.
    data["Estado_cliente"] = data["Churn"].map(
        {0: "Cliente actual", 1: "Cliente que canceló"}
    )

    # Agrupa edad en bandas de 10 años únicamente para comparaciones demográficas agregadas.
    age_bins = [20, 30, 40, 50, 60, 70, 80]
    age_labels = ["20-29", "30-39", "40-49", "50-59", "60-69", "70-79"]
    data["Age_Band"] = pd.cut(
        data["Customer_Age"],
        bins=age_bins,
        labels=age_labels,
        right=False,
        include_lowest=True,
    )

    return data


try:
    df = load_data()
except Exception as exc:
    st.error(f"No fue posible cargar el dataset: {exc}")
    st.stop()
    raise SystemExit(1)


# Umbrales globales basados en cuantiles del dataset completo.
# Permanecen fijos al filtrar para que la definición de las señales no cambie entre segmentos.
RISK_THRESHOLDS = {
    "trans_q25": float(df["Total_Trans_Ct"].quantile(0.25)),
    "trans_q50": float(df["Total_Trans_Ct"].quantile(0.50)),
    "trans_q75": float(df["Total_Trans_Ct"].quantile(0.75)),
    "ct_change_q25": float(df["Total_Ct_Chng_Q4_Q1"].quantile(0.25)),
    "inactive_q75": float(df["Months_Inactive_12_mon"].quantile(0.75)),
}

# Segmentación descriptiva: suma 1 señal por cada condición conductual adversa.
# No es un modelo predictivo validado; sirve para priorización transparente y exploratoria.
df["Risk_Score"] = (
    (df["Total_Trans_Ct"] <= RISK_THRESHOLDS["trans_q25"]).astype(int)
    + (df["Total_Ct_Chng_Q4_Q1"] <= RISK_THRESHOLDS["ct_change_q25"]).astype(int)
    + (df["Months_Inactive_12_mon"] >= RISK_THRESHOLDS["inactive_q75"]).astype(int)
)
df["Risk_Segment"] = df["Risk_Score"].map({0: "Bajo", 1: "Bajo", 2: "Medio", 3: "Alto"})

overall_churn = float(df["Churn"].mean())

# Métricas globales calculadas, nunca hardcodeadas, para usar como fallback cuando
# una selección filtrada no contiene ambos estados del cliente.
GLOBAL_MEDIANS = {
    (col, churn): float(df.loc[df["Churn"] == churn, col].median())
    for col in ["Total_Trans_Ct", "Total_Trans_Amt", "Months_Inactive_12_mon", "Customer_Age"]
    for churn in [0, 1]
}


# ==========================================================
# FUNCIONES ANALÍTICAS Y VISUALES
# ==========================================================
def pct(value: float, decimals: int = 1) -> str:
    if pd.isna(value):
        return "N/D"
    return f"{value * 100:.{decimals}f}%"


def pp(value: float, decimals: int = 1) -> str:
    if pd.isna(value):
        return "N/D"
    return f"{value * 100:+.{decimals}f} pp"


def compact_int(value: float) -> str:
    return f"{int(round(value)):,}"


def auc_from_score(data: pd.DataFrame, score: pd.Series) -> float:
    """AUC por rangos. 0.50 = sin separación; 1.00 = separación perfecta."""
    valid = pd.DataFrame({"score": score, "Churn": data["Churn"]}).dropna()
    if valid["Churn"].nunique() < 2 or valid["score"].nunique() < 2:
        return float("nan")

    ranks = valid["score"].rank(method="average")
    pos = valid["Churn"] == 1
    n_pos = int(pos.sum())
    n_neg = int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    auc = (ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    return float(max(auc, 1 - auc))


def numeric_signal_auc(data: pd.DataFrame, column: str) -> float:
    return auc_from_score(data, data[column])


def categorical_signal_auc(data: pd.DataFrame, column: str) -> float:
    """Ordena categorías por tasa observada de churn y mide su separación descriptiva."""
    valid = data[[column, "Churn"]].dropna().copy()
    if valid["Churn"].nunique() < 2 or valid[column].nunique() < 2:
        return float("nan")
    category_rate = valid.groupby(column, observed=True)["Churn"].mean()
    score = valid[column].map(category_rate)
    return auc_from_score(valid, score)


def signal_strength_table(data: pd.DataFrame) -> pd.DataFrame:
    """Construye una comparación univariada común entre demografía y comportamiento."""
    rows = []

    for col, label in BEHAVIOR_VARS.items():
        auc = numeric_signal_auc(data, col)
        if pd.notna(auc):
            rows.append({"variable": label, "bloque": "Comportamiento", "auc": auc})

    for col, (label, kind) in DEMOGRAPHIC_VARS.items():
        auc = numeric_signal_auc(data, col) if kind == "numeric" else categorical_signal_auc(data, col)
        if pd.notna(auc):
            rows.append({"variable": label, "bloque": "Demografía", "auc": auc})

    if not rows:
        return pd.DataFrame(columns=["variable", "bloque", "auc", "separacion"])

    result = pd.DataFrame(rows)
    # 0.50 es la línea base de no separación; mostrar el exceso evita una barra truncada engañosa.
    result["separacion"] = (result["auc"] - 0.50).clip(lower=0)
    return result.sort_values("auc", ascending=False).reset_index(drop=True)


def strongest_signal_by_block(data: pd.DataFrame, block: str):
    table = signal_strength_table(data)
    subset = table[table["bloque"] == block]
    if subset.empty:
        return None, float("nan")
    row = subset.iloc[0]
    return str(row["variable"]), float(row["auc"])


def demographic_spread(data: pd.DataFrame):
    """Mayor brecha demográfica entre grupos con base mínima suficiente."""
    min_n = max(30, int(len(data) * 0.01))
    candidates = []

    for col in ["Income_Category", "Education_Level", "Marital_Status", "Gender", "Age_Band"]:
        temp = (
            data.dropna(subset=[col])
            .groupby(col, observed=True)
            .agg(n=("Churn", "size"), churn_rate=("Churn", "mean"))
            .reset_index()
        )
        temp = temp[temp["n"] >= min_n]
        if len(temp) >= 2:
            high = temp.loc[temp["churn_rate"].idxmax()]
            low = temp.loc[temp["churn_rate"].idxmin()]
            candidates.append(
                {
                    "variable": DEMOGRAPHIC_LABELS[col],
                    "spread": float(high["churn_rate"] - low["churn_rate"]),
                    "high_group": str(high[col]),
                    "high_rate": float(high["churn_rate"]),
                    "low_group": str(low[col]),
                    "low_rate": float(low["churn_rate"]),
                }
            )

    return max(candidates, key=lambda x: x["spread"]) if candidates else None


def status_median(data: pd.DataFrame, column: str, churn_value: int) -> float:
    series = data.loc[data["Churn"] == churn_value, column].dropna()
    return float(series.median()) if not series.empty else float("nan")


def evidence_caption(text: str) -> None:
    st.markdown(f'<div class="evidence-line">{text}</div>', unsafe_allow_html=True)


def base_layout(fig, height=390, showlegend=False):
    fig.update_layout(
        height=height,
        paper_bgcolor=COLORS["white"],
        plot_bgcolor=COLORS["white"],
        font=dict(family="Arial, sans-serif", color=COLORS["text"], size=13),
        margin=dict(l=20, r=20, t=12, b=35),
        showlegend=showlegend,
        hoverlabel=dict(bgcolor=COLORS["white"], font_color=COLORS["text"]),
    )
    fig.update_xaxes(
        showgrid=False,
        zeroline=False,
        linecolor=COLORS["grid"],
        tickfont=dict(color=COLORS["muted"]),
        title_font=dict(color=COLORS["muted"]),
    )
    fig.update_yaxes(
        showgrid=False,
        zeroline=False,
        linecolor=COLORS["grid"],
        tickfont=dict(color=COLORS["muted"]),
        title_font=dict(color=COLORS["muted"]),
    )
    return fig


def plot(fig, key=None):
    st.plotly_chart(
        fig,
        width="stretch",
        key=key,
        config={"displayModeBar": False, "responsive": True},
    )


# ==========================================================
# SIDEBAR Y FILTROS GLOBALES
# ==========================================================
st.sidebar.markdown("### Filtros globales")
st.sidebar.caption("La selección actualiza KPIs, visualizaciones y conclusiones.")

age_min = int(df["Customer_Age"].min())
age_max = int(df["Customer_Age"].max())
age_range = st.sidebar.slider(
    "Edad",
    min_value=age_min,
    max_value=age_max,
    value=(age_min, age_max),
)

income_options = [x for x in INCOME_ORDER if x in df["Income_Category"].unique()]
income_sel = st.sidebar.multiselect("Ingresos", options=income_options, default=income_options)

gender_options = sorted(df["Gender"].dropna().unique())
gender_sel = st.sidebar.multiselect("Género", options=gender_options, default=gender_options)

card_options = [x for x in CARD_ORDER if x in df["Card_Category"].unique()]
card_sel = st.sidebar.multiselect("Categoría de tarjeta", options=card_options, default=card_options)

with st.sidebar.expander("Más filtros"):
    education_options = [x for x in EDUCATION_ORDER if x in df["Education_Level"].unique()]
    education_sel = st.multiselect("Educación", options=education_options, default=education_options)

    marital_options = sorted(df["Marital_Status"].dropna().unique())
    marital_sel = st.multiselect("Estado civil", options=marital_options, default=marital_options)

mask = (
    df["Customer_Age"].between(age_range[0], age_range[1])
    & df["Income_Category"].isin(income_sel)
    & df["Gender"].isin(gender_sel)
    & df["Card_Category"].isin(card_sel)
    & df["Education_Level"].isin(education_sel)
    & df["Marital_Status"].isin(marital_sel)
)
filtered = df.loc[mask].copy()

if filtered.empty:
    st.warning("La combinación de filtros no contiene clientes. Amplía la selección para continuar.")
    st.stop()

if len(filtered) < 100:
    st.warning(
        "La selección tiene menos de 100 clientes. Interpreta tasas y diferencias con cautela por el tamaño de muestra."
    )


# ==========================================================
# ENCABEZADO EJECUTIVO Y KPIs
# ==========================================================
st.title("Customer Retention Intelligence")
st.markdown("### Qué señales distinguen el abandono y dónde priorizar la retención")

current_churn = float(filtered["Churn"].mean())
current_lost = int(filtered["Churn"].sum())
current_three_signals = int(((filtered["Risk_Score"] == 3) & (filtered["Churn"] == 0)).sum())

k1, k2, k3, k4 = st.columns(4)
k1.metric("Clientes analizados", compact_int(len(filtered)))
k2.metric(
    "Churn rate",
    pct(current_churn),
    delta=pp(current_churn - overall_churn),
    delta_color="inverse",
)
k3.metric("Clientes perdidos", compact_int(current_lost))
k4.metric("Clientes actuales con 3 señales", compact_int(current_three_signals))

behavior_label, behavior_auc = strongest_signal_by_block(filtered, "Comportamiento")
demo_label, demo_auc = strongest_signal_by_block(filtered, "Demografía")

if pd.notna(behavior_auc) and pd.notna(demo_auc):
    executive_text = (
        f"Con los filtros actuales, el churn es <b>{pct(current_churn)}</b>, "
        f"{abs((current_churn - overall_churn) * 100):.1f} pp "
        f"{'por encima' if current_churn >= overall_churn else 'por debajo'} del promedio general. "
        f"La mejor señal conductual es <b>{behavior_label}</b> (AUC descriptivo {behavior_auc:.2f}), "
        f"frente a <b>{demo_label}</b> ({demo_auc:.2f}) como mejor señal demográfica."
    )
else:
    executive_text = (
        f"Con los filtros actuales, el churn es <b>{pct(current_churn)}</b>. "
        "La selección no contiene suficiente variación para comparar de forma estable ambos bloques de señales."
    )

st.markdown(f'<div class="executive-note">{executive_text}</div>', unsafe_allow_html=True)
st.caption(
    "AUC descriptivo univariado: 0.50 = sin separación y 1.00 = separación perfecta. "
    "Para variables categóricas se ordenan las categorías por su tasa observada de churn. "
    "Es una medida descriptiva, no un modelo predictivo validado ni evidencia causal."
)


# ==========================================================
# PESTAÑAS NARRATIVAS
# ==========================================================
tab1, tab2, tab3 = st.tabs(
    [
        "1. ¿Dónde está realmente el problema?",
        "2. ¿Qué señales distinguen a quienes cancelan?",
        "3. ¿A quién debería priorizar el banco?",
    ]
)


# ==========================================================
# TAB 1 — DEMOGRAFÍA VS. COMPORTAMIENTO
# ==========================================================
with tab1:
    st.markdown("## ¿Estamos buscando el riesgo en el lugar correcto?")
    st.markdown(
        "Primero contrastamos las dos hipótesis con una misma lógica de separación descriptiva. "
        "Después revisamos si ingreso y edad muestran brechas suficientemente grandes para orientar la retención."
    )

    signal_table = signal_strength_table(filtered)
    if not signal_table.empty and signal_table["bloque"].nunique() == 2:
        top_behavior = signal_table[signal_table["bloque"] == "Comportamiento"].iloc[0]
        top_demo = signal_table[signal_table["bloque"] == "Demografía"].iloc[0]
        auc_gap = float(top_behavior["auc"] - top_demo["auc"])

        if auc_gap >= 0.10:
            strength_title = (
                f"El comportamiento distingue mucho mejor el churn: {top_behavior['auc']:.2f} vs. {top_demo['auc']:.2f} de AUC descriptivo"
            )
        else:
            strength_title = (
                f"La ventaja del comportamiento es limitada en esta selección: {top_behavior['auc']:.2f} vs. {top_demo['auc']:.2f}"
            )
        st.markdown(f"#### {strength_title}")
        evidence_caption(
            f"Mejor señal conductual: {top_behavior['variable']}. Mejor señal demográfica: {top_demo['variable']}. "
            f"Brecha de AUC descriptivo: {auc_gap:+.2f}."
        )

        # Selecciona las 4 señales conductuales y 3 demográficas más fuertes para evitar una lista larga.
        strength_view = pd.concat(
            [
                signal_table[signal_table["bloque"] == "Comportamiento"].head(4),
                signal_table[signal_table["bloque"] == "Demografía"].head(3),
            ],
            ignore_index=True,
        ).sort_values("auc", ascending=True)
        strength_view["auc_label"] = strength_view["auc"].map(lambda x: f"AUC {x:.2f}")
        strength_view["bar_color"] = strength_view["bloque"].map(
            {"Comportamiento": COLORS["primary"], "Demografía": COLORS["existing"]}
        )

        fig_strength = px.bar(
            strength_view,
            x="separacion",
            y="variable",
            orientation="h",
            text="auc_label",
            custom_data=["bloque", "auc"],
        )
        fig_strength.update_traces(
            marker_color=strength_view["bar_color"],
            textposition="outside",
            cliponaxis=False,
            hovertemplate=(
                "%{y}<br>Bloque: %{customdata[0]}<br>AUC descriptivo: %{customdata[1]:.2f}"
                "<extra></extra>"
            ),
        )
        fig_strength.update_xaxes(visible=False, range=[0, max(0.34, float(strength_view["separacion"].max()) * 1.25)])
        fig_strength.update_yaxes(title=None)
        base_layout(fig_strength, height=385)
        plot(fig_strength, key="signal_strength")
        st.caption("La longitud muestra separación por encima de 0.50; azul = comportamiento, gris = demografía.")
    else:
        st.info("La selección actual no permite comparar de forma estable demografía y comportamiento porque falta variación suficiente.")

    left, right = st.columns([1.03, 0.97])

    with left:
        income = (
            filtered.groupby("Income_Category", observed=True)
            .agg(clientes=("Churn", "size"), churn_rate=("Churn", "mean"))
            .reset_index()
        )
        income["Income_Category"] = pd.Categorical(
            income["Income_Category"], categories=INCOME_ORDER, ordered=True
        )
        income = income.sort_values("Income_Category")
        income["rate_label"] = income["churn_rate"].map(lambda x: f"{x:.1%}")
        income_spread = (
            float(income["churn_rate"].max() - income["churn_rate"].min()) if len(income) > 1 else 0.0
        )

        income_title = (
            "El ingreso apenas cambia el churn"
            if income_spread < 0.06
            else "El ingreso muestra una brecha que merece atención"
        )
        st.markdown(f"#### {income_title}")
        evidence_caption(f"Brecha entre categorías: {income_spread * 100:.1f} puntos porcentuales.")

        max_income_cat = income.loc[income["churn_rate"].idxmax(), "Income_Category"] if not income.empty else None
        income["bar_color"] = income["Income_Category"].map(
            lambda c: COLORS["risk"] if c == max_income_cat else COLORS["existing"]
        )
        fig_income = px.bar(
            income,
            x="churn_rate",
            y="Income_Category",
            orientation="h",
            text="rate_label",
            custom_data=["clientes"],
        )
        fig_income.update_traces(
            marker_color=income["bar_color"],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}<br>Churn: %{x:.1%}<br>Clientes: %{customdata[0]:,.0f}<extra></extra>",
        )
        fig_income.add_vline(
            x=current_churn,
            line_dash="dot",
            line_color=COLORS["muted"],
            line_width=1,
            annotation_text=f"Promedio {pct(current_churn)}",
            annotation_position="top",
            annotation_font_color=COLORS["muted"],
            annotation_font_size=11,
        )
        fig_income.update_xaxes(visible=False, range=[0, max(0.28, float(income["churn_rate"].max()) * 1.30)])
        fig_income.update_yaxes(title=None)
        base_layout(fig_income, height=370)
        plot(fig_income, key="income_bar")

    with right:
        med_existing_age = status_median(filtered, "Customer_Age", 0)
        med_attrited_age = status_median(filtered, "Customer_Age", 1)
        age_gap = (
            abs(med_attrited_age - med_existing_age)
            if pd.notna(med_existing_age) and pd.notna(med_attrited_age)
            else float("nan")
        )
        if pd.notna(age_gap) and age_gap <= 2:
            age_title = "La edad ofrece poca separación entre ambos grupos"
        elif pd.notna(age_gap):
            age_title = "La edad muestra una diferencia visible entre medianas"
        else:
            age_title = "La selección actual no permite comparar edad entre estados"
        st.markdown(f"#### {age_title}")
        if pd.notna(med_existing_age) and pd.notna(med_attrited_age):
            evidence_caption(
                f"Mediana: {med_existing_age:.0f} años en clientes actuales vs. {med_attrited_age:.0f} en quienes cancelaron."
            )

        fig_age = px.histogram(
            filtered,
            x="Customer_Age",
            color="Estado_cliente",
            color_discrete_map=STATUS_COLORS,
            category_orders={"Estado_cliente": STATUS_ORDER},
            nbins=25,
            histnorm="percent",
            opacity=0.60,
            barmode="overlay",
        )
        fig_age.update_traces(hovertemplate="Edad: %{x}<br>Participación: %{y:.1f}%<extra></extra>")
        fig_age.update_xaxes(title="Edad")
        fig_age.update_yaxes(title="% dentro de cada estado", ticksuffix="%", nticks=4)
        base_layout(fig_age, height=370, showlegend=True)
        fig_age.update_layout(
            legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0, title=None)
        )
        plot(fig_age, key="age_hist")

    demo_now = demographic_spread(filtered)
    if demo_now and pd.notna(behavior_auc) and pd.notna(demo_auc):
        st.markdown(
            (
                '<div class="executive-note"><b>Lectura ejecutiva.</b> '
                f'La mayor brecha demográfica con base suficiente aparece en <b>{demo_now["variable"]}</b>: '
                f'{pct(demo_now["high_rate"])} vs. {pct(demo_now["low_rate"])}, una diferencia de '
                f'{demo_now["spread"] * 100:.1f} pp. Sin embargo, la mejor señal conductual alcanza '
                f'un AUC descriptivo de <b>{behavior_auc:.2f}</b> frente a <b>{demo_auc:.2f}</b> en demografía.<br><br>'
                '<b>Decisión.</b> Usar la demografía para personalizar la intervención; usar señales de comportamiento '
                'como base principal de monitoreo y priorización.</div>'
            ),
            unsafe_allow_html=True,
        )


# ==========================================================
# TAB 2 — SEÑALES DE COMPORTAMIENTO
# ==========================================================
with tab2:
    st.markdown("## ¿Qué patrones de uso distinguen a quienes cancelan?")
    st.markdown(
        "Ahora pasamos de quién es el cliente a cómo usa la tarjeta. Buscamos diferencias observables en frecuencia, "
        "monto e inactividad que puedan convertirse en señales operativas de seguimiento."
    )

    med_ct_existing = status_median(filtered, "Total_Trans_Ct", 0)
    med_ct_attrited = status_median(filtered, "Total_Trans_Ct", 1)
    ct_gap_pct = (
        (med_ct_attrited - med_ct_existing) / med_ct_existing
        if pd.notna(med_ct_existing) and pd.notna(med_ct_attrited) and med_ct_existing != 0
        else float("nan")
    )

    col_a, col_b = st.columns([0.95, 1.05])

    with col_a:
        st.markdown("#### Quienes cancelan operan con una frecuencia mucho menor")
        if pd.notna(ct_gap_pct):
            evidence_caption(
                f"Mediana: {med_ct_attrited:.0f} vs. {med_ct_existing:.0f} transacciones; {abs(ct_gap_pct) * 100:.0f}% menos entre quienes cancelan."
            )
        fig_box = px.box(
            filtered,
            x="Estado_cliente",
            y="Total_Trans_Ct",
            color="Estado_cliente",
            color_discrete_map=STATUS_COLORS,
            category_orders={"Estado_cliente": STATUS_ORDER},
            points=False,
        )
        fig_box.update_traces(hovertemplate="%{x}<br>Transacciones: %{y}<extra></extra>")
        fig_box.update_xaxes(title=None)
        fig_box.update_yaxes(title="Transacciones totales", nticks=5, showgrid=True, gridcolor=COLORS["grid"])
        base_layout(fig_box, height=405, showlegend=False)
        plot(fig_box, key="trans_box")

    with col_b:
        decile_source = filtered[["Total_Trans_Ct", "Churn"]].dropna().copy()
        n_unique = decile_source["Total_Trans_Ct"].nunique()
        if len(decile_source) >= 20 and n_unique >= 4:
            q = min(10, n_unique)
            decile_source["bin"] = pd.qcut(decile_source["Total_Trans_Ct"], q=q, duplicates="drop")
            deciles = (
                decile_source.groupby("bin", observed=True)
                .agg(
                    clientes=("Churn", "size"),
                    churn_rate=("Churn", "mean"),
                    trans_med=("Total_Trans_Ct", "median"),
                )
                .reset_index()
                .sort_values("trans_med")
                .reset_index(drop=True)
            )
            peak_idx = int(deciles["churn_rate"].idxmax())
            key_idx = {0, peak_idx, len(deciles) - 1}
            deciles["label"] = [
                f"{rate:.1%}" if i in key_idx else "" for i, rate in enumerate(deciles["churn_rate"])
            ]
            peak = deciles.loc[peak_idx]
            end = deciles.iloc[-1]

            st.markdown("#### El churn se concentra en la zona de baja actividad y cae al aumentar la frecuencia")
            evidence_caption(
                f"Pico observado: {peak['churn_rate']:.1%} cerca de {peak['trans_med']:.0f} transacciones; "
                f"en el grupo más activo cae a {end['churn_rate']:.1%}."
            )
            fig_line = px.line(
                deciles,
                x="trans_med",
                y="churn_rate",
                markers=True,
                text="label",
                custom_data=["clientes"],
                color_discrete_sequence=[COLORS["risk"]],
            )
            fig_line.update_traces(
                textposition="top center",
                line_width=3,
                marker_size=8,
                hovertemplate=(
                    "Mediana del grupo: %{x:.0f} transacciones<br>Churn: %{y:.1%}"
                    "<br>Clientes: %{customdata[0]:,.0f}<extra></extra>"
                ),
            )
            fig_line.update_xaxes(title="Mediana de transacciones del grupo")
            fig_line.update_yaxes(title=None, tickformat=".0%", nticks=4, showgrid=False)
            base_layout(fig_line, height=405)
            plot(fig_line, key="frequency_line")
        else:
            st.markdown("#### La selección es demasiado pequeña para una lectura estable por grupos de frecuencia")
            st.info("Amplía los filtros para recuperar esta comparación.")

    med_amt_existing = status_median(filtered, "Total_Trans_Amt", 0)
    med_amt_attrited = status_median(filtered, "Total_Trans_Amt", 1)
    amt_gap = (
        (med_amt_attrited - med_amt_existing) / med_amt_existing
        if pd.notna(med_amt_existing) and pd.notna(med_amt_attrited) and med_amt_existing != 0
        else float("nan")
    )

    st.markdown("#### La desconexión combina menor frecuencia y menor monto transaccionado")
    if pd.notna(amt_gap) and pd.notna(ct_gap_pct):
        evidence_caption(
            f"Medianas entre quienes cancelan: {abs(ct_gap_pct) * 100:.0f}% menos transacciones y "
            f"{abs(amt_gap) * 100:.0f}% menos monto frente a clientes actuales."
        )

    fig_scatter = go.Figure()
    for status in STATUS_ORDER:
        temp = filtered[filtered["Estado_cliente"] == status]
        if temp.empty:
            continue
        fig_scatter.add_trace(
            go.Scattergl(
                x=temp["Total_Trans_Ct"],
                y=temp["Total_Trans_Amt"],
                mode="markers",
                name=status,
                marker=dict(
                    color=STATUS_COLORS[status],
                    size=6 if status == "Cliente que canceló" else 5,
                    opacity=0.58 if status == "Cliente que canceló" else 0.18,
                ),
                customdata=temp[["Months_Inactive_12_mon", "Total_Ct_Chng_Q4_Q1"]],
                hovertemplate=(
                    f"{status}<br>Transacciones: %{{x:,.0f}}<br>Monto: $%{{y:,.0f}}"
                    "<br>Meses inactivo: %{customdata[0]:.0f}"
                    "<br>Cambio frecuencia Q4/Q1: %{customdata[1]:.2f}<extra></extra>"
                ),
            )
        )
    fig_scatter.update_xaxes(title="Transacciones totales", showgrid=False, nticks=6)
    fig_scatter.update_yaxes(
        title="Monto transaccionado", tickprefix="$", separatethousands=True, showgrid=False, nticks=5
    )
    base_layout(fig_scatter, height=455, showlegend=True)
    fig_scatter.update_layout(
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0, title=None)
    )
    plot(fig_scatter, key="amount_count_scatter")

    heat = filtered[["Months_Inactive_12_mon", "Total_Trans_Ct", "Churn"]].copy()
    trans_bins = [
        -float("inf"),
        RISK_THRESHOLDS["trans_q25"],
        RISK_THRESHOLDS["trans_q50"],
        RISK_THRESHOLDS["trans_q75"],
        float("inf"),
    ]
    trans_labels = ["Q1 - baja", "Q2", "Q3", "Q4 - alta"]
    heat["Banda_transacciones"] = pd.cut(
        heat["Total_Trans_Ct"], bins=trans_bins, labels=trans_labels, include_lowest=True
    )
    heat_summary = (
        heat.groupby(["Months_Inactive_12_mon", "Banda_transacciones"], observed=True)
        .agg(churn_rate=("Churn", "mean"), clientes=("Churn", "size"))
        .reset_index()
    )

    if not heat_summary.empty:
        min_cell_n = max(10, int(len(filtered) * 0.003))
        qualified = heat_summary[heat_summary["clientes"] >= min_cell_n]
        peak_cell = (
            qualified.loc[qualified["churn_rate"].idxmax()]
            if not qualified.empty
            else heat_summary.loc[heat_summary["churn_rate"].idxmax()]
        )
        st.markdown("#### Baja frecuencia e inactividad concentran el mayor churn observado")
        evidence_caption(
            f"Celda con mayor tasa y base suficiente: {int(peak_cell['Months_Inactive_12_mon'])} mes(es) inactivo, "
            f"{peak_cell['Banda_transacciones']}, {peak_cell['churn_rate']:.1%} de churn."
        )

        z = (
            heat_summary.pivot(
                index="Months_Inactive_12_mon", columns="Banda_transacciones", values="churn_rate"
            ).reindex(columns=trans_labels)
        )
        n = (
            heat_summary.pivot(
                index="Months_Inactive_12_mon", columns="Banda_transacciones", values="clientes"
            ).reindex(columns=trans_labels)
        )
        flat_values = pd.Series(z.values.ravel()).dropna()
        zmax = max(0.55, float(flat_values.quantile(0.95)) if not flat_values.empty else 0.55)
        fig_heat = go.Figure(
            go.Heatmap(
                z=z.values,
                x=z.columns.astype(str),
                y=z.index.astype(str),
                customdata=n.values,
                zmin=0,
                zmax=zmax,
                colorscale=[[0, "#F3F4F6"], [0.45, "#E7C7C7"], [1, COLORS["risk"]]],
                showscale=False,
                texttemplate="%{z:.0%}",
                hovertemplate=(
                    "Frecuencia: %{x}<br>Meses inactivo: %{y}<br>Churn: %{z:.1%}"
                    "<br>Clientes: %{customdata:,.0f}<extra></extra>"
                ),
            )
        )
        fig_heat.update_xaxes(title="Nivel de frecuencia transaccional")
        fig_heat.update_yaxes(title="Meses de inactividad")
        base_layout(fig_heat, height=405)
        plot(fig_heat, key="risk_heatmap")

    behavior_now_label, behavior_now_auc = strongest_signal_by_block(filtered, "Comportamiento")
    if pd.notna(behavior_now_auc):
        st.markdown(
            (
                '<div class="risk-note"><b>Lectura ejecutiva.</b> '
                f'La señal individual con mayor separación descriptiva es <b>{behavior_now_label}</b> '
                f'(AUC {behavior_now_auc:.2f}). La evidencia combina menor frecuencia, menor monto y mayor concentración '
                'de churn cuando se acumulan condiciones de baja actividad.<br><br>'
                '<b>Decisión.</b> Monitorear cambios de uso y elevar la prioridad cuando varias señales adversas coincidan; '
                'no esperar a una desconexión total para intervenir.</div>'
            ),
            unsafe_allow_html=True,
        )


# ==========================================================
# TAB 3 — PRIORIZACIÓN Y ACCIÓN
# ==========================================================
with tab3:
    st.markdown("## ¿Qué clientes deberían entrar primero en una estrategia preventiva?")
    st.markdown(
        "La priorización usa tres señales observables con umbrales transparentes. No estima una probabilidad individual "
        "de churn y no sustituye un modelo predictivo validado."
    )

    threshold_text = (
        f"<b>Señales:</b> frecuencia ≤ {RISK_THRESHOLDS['trans_q25']:.0f} transacciones; "
        f"cambio reciente de frecuencia ≤ {RISK_THRESHOLDS['ct_change_q25']:.3f}; "
        f"inactividad ≥ {RISK_THRESHOLDS['inactive_q75']:.0f} meses. "
        "Cada condición suma una señal; 3 señales = prioridad alta."
    )
    st.markdown(f'<div class="executive-note">{threshold_text}</div>', unsafe_allow_html=True)

    score_summary = (
        filtered.groupby("Risk_Score", observed=True)
        .agg(clientes=("Churn", "size"), churn_rate=("Churn", "mean"), perdidos=("Churn", "sum"))
        .reindex([0, 1, 2, 3])
        .dropna(subset=["clientes"])
        .reset_index()
    )
    score_summary["score_label"] = score_summary["Risk_Score"].map(
        {0: "0 señales", 1: "1 señal", 2: "2 señales", 3: "3 señales"}
    )
    score_summary["rate_label"] = score_summary["churn_rate"].map(lambda x: f"{x:.1%}")
    score_summary["bar_color"] = score_summary["Risk_Score"].map(
        {0: COLORS["existing"], 1: COLORS["existing"], 2: COLORS["primary"], 3: COLORS["risk"]}
    )

    if not score_summary.empty:
        first_rate = float(score_summary.iloc[0]["churn_rate"])
        last_rate = float(score_summary.iloc[-1]["churn_rate"])
        last_score = int(score_summary.iloc[-1]["Risk_Score"])
        if last_score == 3:
            score_title = f"El churn escala de {first_rate:.1%} a {last_rate:.1%} al acumularse las 3 señales"
        else:
            score_title = "El churn aumenta a medida que se acumulan señales adversas en la selección"
        st.markdown(f"#### {score_title}")
        evidence_caption("La relación se muestra por número exacto de señales antes de agrupar en Bajo, Medio y Alto.")

        fig_score = px.bar(
            score_summary,
            x="score_label",
            y="churn_rate",
            text="rate_label",
            custom_data=["clientes", "perdidos"],
        )
        fig_score.update_traces(
            marker_color=score_summary["bar_color"],
            textposition="outside",
            cliponaxis=False,
            hovertemplate=(
                "%{x}<br>Churn: %{y:.1%}<br>Clientes: %{customdata[0]:,.0f}"
                "<br>Cancelaron: %{customdata[1]:,.0f}<extra></extra>"
            ),
        )
        fig_score.update_xaxes(title=None)
        fig_score.update_yaxes(visible=False, range=[0, max(0.72, float(score_summary["churn_rate"].max()) * 1.18)])
        base_layout(fig_score, height=390)
        plot(fig_score, key="signal_accumulation")

    # Tabla accionable: solo clientes actuales con las tres señales, ordenados por severidad observable.
    priority = filtered[(filtered["Risk_Score"] == 3) & (filtered["Churn"] == 0)].copy()
    priority = priority.sort_values(
        ["Total_Trans_Ct", "Total_Ct_Chng_Q4_Q1", "Months_Inactive_12_mon"],
        ascending=[True, True, False],
    )
    priority_view = priority[
        [
            "CLIENTNUM",
            "Income_Category",
            "Card_Category",
            "Total_Trans_Ct",
            "Total_Trans_Amt",
            "Total_Ct_Chng_Q4_Q1",
            "Months_Inactive_12_mon",
        ]
    ].rename(
        columns={
            "CLIENTNUM": "Cliente ID",
            "Income_Category": "Ingresos",
            "Card_Category": "Tarjeta",
            "Total_Trans_Ct": "Transacciones",
            "Total_Trans_Amt": "Monto transaccionado",
            "Total_Ct_Chng_Q4_Q1": "Cambio frecuencia Q4/Q1",
            "Months_Inactive_12_mon": "Meses inactivo",
        }
    )

    st.markdown(
        f"#### {len(priority_view):,} clientes actuales cumplen las 3 señales y forman la primera lista de priorización"
    )
    st.dataframe(
        priority_view.head(20),
        width="stretch",
        hide_index=True,
        column_config={
            "Monto transaccionado": st.column_config.NumberColumn(format="$%.0f"),
            "Cambio frecuencia Q4/Q1": st.column_config.NumberColumn(format="%.3f"),
        },
    )
    st.download_button(
        "Descargar lista completa de clientes prioritarios",
        data=priority_view.to_csv(index=False).encode("utf-8"),
        file_name="clientes_prioritarios_retencion.csv",
        mime="text/csv",
        disabled=priority_view.empty,
    )

    # Recomendaciones derivadas directamente de los hallazgos calculados.
    med_inactive_existing = status_median(filtered, "Months_Inactive_12_mon", 0)
    med_inactive_attrited = status_median(filtered, "Months_Inactive_12_mon", 1)

    display_ct_existing = med_ct_existing if pd.notna(med_ct_existing) else GLOBAL_MEDIANS[("Total_Trans_Ct", 0)]
    display_ct_attrited = med_ct_attrited if pd.notna(med_ct_attrited) else GLOBAL_MEDIANS[("Total_Trans_Ct", 1)]

    high_rate_row = score_summary.loc[score_summary["Risk_Score"] == 3, "churn_rate"] if not score_summary.empty else pd.Series(dtype=float)
    churn_three_signals = float(high_rate_row.iloc[0]) if not high_rate_row.empty else float("nan")

    st.markdown("### Tres decisiones ejecutivas")
    rec1, rec2, rec3 = st.columns(3)

    with rec1:
        st.markdown("**1. Usar la caída de frecuencia como alerta temprana**")
        st.write(
            f"Hallazgo: la mediana es {display_ct_attrited:.0f} transacciones entre quienes cancelaron vs. "
            f"{display_ct_existing:.0f} en clientes actuales."
        )
        st.write(
            "Acción: monitorear deterioro de frecuencia y elevar prioridad cuando coincida con otras señales adversas."
        )

    with rec2:
        st.markdown("**2. Priorizar señales acumuladas, no demografía aislada**")
        if pd.notna(churn_three_signals):
            st.write(f"Hallazgo: los clientes con 3 señales registran {churn_three_signals:.1%} de churn observado en la selección.")
        else:
            st.write("Hallazgo: la selección actual no contiene una base suficiente de clientes con 3 señales.")
        st.write("Acción: dar mayor urgencia a quienes combinan baja frecuencia, deterioro reciente e inactividad.")

    with rec3:
        st.markdown("**3. Validar la regla antes de automatizar decisiones**")
        if pd.notna(med_inactive_existing) and pd.notna(med_inactive_attrited):
            st.write(
                f"Hallazgo: la mediana de inactividad es {med_inactive_attrited:.0f} mes(es) entre quienes cancelaron "
                f"vs. {med_inactive_existing:.0f} en clientes actuales."
            )
        else:
            st.write("Hallazgo: la selección actual no permite comparar inactividad entre ambos estados.")
        st.write("Acción: ejecutar un piloto, medir respuesta y churn posterior, y validar/refinar umbrales antes de escalar.")

    st.markdown(
        (
            '<div class="risk-note"><b>Lectura ejecutiva.</b> '
            f'La regla identifica <b>{current_three_signals:,}</b> clientes actuales con las tres señales en la selección vigente. '
            'Esto convierte asociaciones descriptivas en una lista concreta de priorización sin presentarla como predicción individual.<br><br>'
            '<b>Decisión.</b> Empezar con un piloto de retención sobre este grupo, medir resultados reales y usar esa evidencia '
            'para validar un modelo predictivo formal antes de automatizar acciones a escala.</div>'
        ),
        unsafe_allow_html=True,
    )


st.markdown("---")
st.caption(
    "Fuente: BankChurners.csv. El análisis identifica asociaciones y capacidad descriptiva de separación; "
    "no demuestra causalidad ni una secuencia temporal individual de abandono."
)
