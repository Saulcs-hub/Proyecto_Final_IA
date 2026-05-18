"""
============================================================
  app.py — Interfaz Streamlit
  Proyecto IA 2do Corte — Google Play Store
  Autores: Carlos Saul Villabona Pinilla
           Edwar Alejandro Jimenez Rios
  UNAB — Ingeniería de Sistemas
============================================================
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix, roc_curve, roc_auc_score

from model import cargar_y_preprocesar, entrenar_modelos, predecir

# ─────────────────────────────────────────────────────────────
#  PALETA
# ─────────────────────────────────────────────────────────────

C_BG       = "#0E1117"
C_SURFACE  = "#161B22"
C_BORDER   = "#30363D"
C_MINT     = "#3DD68C"
C_MINT_DIM = "#1A4731"
C_TEXT     = "#E6EDF3"
C_MUTED    = "#8B949E"
C_RED      = "#F85149"
C_AMBER    = "#D29922"

st.set_page_config(
    page_title="PlayStore — ML Dashboard",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Mono:wght@400;500&family=DM+Sans:wght@300;400;500&display=swap');

/* ══════════════════════════════════════════════
   BASE
══════════════════════════════════════════════ */
html, body, [class*="css"] {{
    font-family: 'DM Sans', sans-serif !important;
    background-color: {C_BG} !important;
    color: {C_TEXT} !important;
}}
.stApp {{ background-color: {C_BG} !important; }}

/* ══════════════════════════════════════════════
   SIDEBAR
══════════════════════════════════════════════ */
section[data-testid="stSidebar"] {{
    background-color: {C_SURFACE} !important;
    border-right: 1px solid {C_BORDER} !important;
}}
section[data-testid="stSidebar"] * {{
    color: {C_TEXT} !important;
}}

/* ══════════════════════════════════════════════
   LABELS DE TODOS LOS INPUTS
══════════════════════════════════════════════ */
label, .stTextInput label, .stSelectbox label,
.stSlider label, .stNumberInput label,
.stRadio label, .stMultiSelect label,
p, span, div {{
    color: {C_TEXT} !important;
}}

/* Label de selectbox, slider, number input */
.stSelectbox > label,
.stSlider > label,
.stNumberInput > label,
[data-testid="stWidgetLabel"] > p,
[data-testid="stWidgetLabel"] {{
    color: {C_TEXT} !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 14px !important;
    font-weight: 500 !important;
    margin-bottom: 4px !important;
}}

/* ══════════════════════════════════════════════
   SELECTBOX — fondo, texto y opciones
══════════════════════════════════════════════ */
/* Contenedor del selectbox */
.stSelectbox > div > div {{
    background-color: {C_SURFACE} !important;
    border: 1px solid {C_BORDER} !important;
    border-radius: 6px !important;
    color: {C_TEXT} !important;
}}
/* Texto seleccionado dentro del selectbox */
.stSelectbox > div > div > div,
.stSelectbox [data-baseweb="select"] > div,
.stSelectbox [data-baseweb="select"] span,
.stSelectbox [data-baseweb="select"] div {{
    background-color: {C_SURFACE} !important;
    color: {C_TEXT} !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 14px !important;
}}
/* Dropdown abierto */
[data-baseweb="menu"],
[data-baseweb="popover"] {{
    background-color: {C_SURFACE} !important;
    border: 1px solid {C_BORDER} !important;
    border-radius: 6px !important;
}}
/* Opciones del dropdown */
[data-baseweb="menu"] li,
[data-baseweb="option"] {{
    background-color: {C_SURFACE} !important;
    color: {C_TEXT} !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 13px !important;
}}
[data-baseweb="menu"] li:hover,
[data-baseweb="option"]:hover {{
    background-color: {C_MINT_DIM} !important;
    color: {C_MINT} !important;
}}
/* Placeholder */
[data-baseweb="select"] [data-testid="stSelectbox"] {{
    color: {C_MUTED} !important;
}}

/* ══════════════════════════════════════════════
   NUMBER INPUT
══════════════════════════════════════════════ */
.stNumberInput > div > div {{
    background-color: {C_SURFACE} !important;
    border: 1px solid {C_BORDER} !important;
    border-radius: 6px !important;
}}
.stNumberInput input {{
    background-color: {C_SURFACE} !important;
    color: {C_TEXT} !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 14px !important;
    border: none !important;
}}
/* Botones +/- */
.stNumberInput button {{
    background-color: {C_BORDER} !important;
    color: {C_TEXT} !important;
    border: none !important;
}}
.stNumberInput button:hover {{
    background-color: {C_MINT} !important;
    color: {C_BG} !important;
}}

/* ══════════════════════════════════════════════
   SLIDER
══════════════════════════════════════════════ */
/* Track */
[data-testid="stSlider"] > div > div > div > div {{
    background-color: {C_BORDER} !important;
}}
/* Relleno activo */
[data-testid="stSlider"] [class*="StyledThumb"] {{
    background-color: {C_MINT} !important;
    border-color: {C_MINT} !important;
}}
/* Valor del slider */
[data-testid="stSlider"] p,
[data-testid="stSlider"] span {{
    color: {C_TEXT} !important;
    font-family: 'DM Mono', monospace !important;
    font-size: 13px !important;
}}

/* ══════════════════════════════════════════════
   RADIO BUTTONS (navegación)
══════════════════════════════════════════════ */
div[role="radiogroup"] label {{
    font-family: 'DM Mono', monospace !important;
    font-size: 12px !important;
    letter-spacing: 0.04em !important;
    color: {C_MUTED} !important;
    padding: 6px 0 !important;
}}
div[role="radiogroup"] label:hover {{
    color: {C_MINT} !important;
}}
div[role="radiogroup"] [aria-checked="true"] + div {{
    color: {C_MINT} !important;
}}

/* ══════════════════════════════════════════════
   METRICAS
══════════════════════════════════════════════ */
[data-testid="metric-container"] {{
    background: {C_SURFACE} !important;
    border: 1px solid {C_BORDER} !important;
    border-radius: 6px !important;
    padding: 18px 20px !important;
}}
[data-testid="metric-container"] label,
[data-testid="metric-container"] [data-testid="stMetricLabel"] p {{
    font-family: 'DM Mono', monospace !important;
    font-size: 10px !important;
    letter-spacing: 0.12em !important;
    text-transform: uppercase !important;
    color: {C_MUTED} !important;
}}
[data-testid="metric-container"] [data-testid="stMetricValue"] {{
    font-family: 'Syne', sans-serif !important;
    font-size: 32px !important;
    font-weight: 700 !important;
    color: {C_TEXT} !important;
}}

/* ══════════════════════════════════════════════
   BOTON PRINCIPAL
══════════════════════════════════════════════ */
.stButton > button {{
    background: {C_MINT} !important;
    color: #0E1117 !important;
    font-family: 'DM Mono', monospace !important;
    font-size: 12px !important;
    font-weight: 700 !important;
    letter-spacing: 0.1em !important;
    text-transform: uppercase !important;
    border: none !important;
    border-radius: 4px !important;
    padding: 12px 0 !important;
    width: 100% !important;
}}
.stButton > button:hover {{
    opacity: 0.85 !important;
    color: #0E1117 !important;
}}

/* ══════════════════════════════════════════════
   TABS
══════════════════════════════════════════════ */
.stTabs [data-baseweb="tab-list"] {{
    background: transparent !important;
    border-bottom: 1px solid {C_BORDER} !important;
    gap: 0 !important;
}}
.stTabs [data-baseweb="tab"] {{
    font-family: 'DM Mono', monospace !important;
    font-size: 11px !important;
    letter-spacing: 0.06em !important;
    color: {C_MUTED} !important;
    background: transparent !important;
    border-radius: 0 !important;
    padding: 10px 20px !important;
    border-bottom: 2px solid transparent !important;
}}
.stTabs [aria-selected="true"] {{
    color: {C_MINT} !important;
    border-bottom: 2px solid {C_MINT} !important;
    background: transparent !important;
}}

/* ══════════════════════════════════════════════
   DATAFRAME
══════════════════════════════════════════════ */
.stDataFrame {{
    border: 1px solid {C_BORDER} !important;
    border-radius: 6px !important;
}}
[data-testid="stDataFrame"] th {{
    background-color: {C_SURFACE} !important;
    color: {C_MINT} !important;
    font-family: 'DM Mono', monospace !important;
    font-size: 11px !important;
}}
[data-testid="stDataFrame"] td {{
    color: {C_TEXT} !important;
    font-size: 12px !important;
}}

/* ══════════════════════════════════════════════
   CODE BLOCKS
══════════════════════════════════════════════ */
code, pre {{
    background-color: {C_SURFACE} !important;
    color: {C_MINT} !important;
    border: 1px solid {C_BORDER} !important;
    border-radius: 4px !important;
    font-family: 'DM Mono', monospace !important;
    font-size: 12px !important;
}}

/* ══════════════════════════════════════════════
   INFO / SUCCESS / WARNING BOXES
══════════════════════════════════════════════ */
[data-testid="stAlert"] {{
    background-color: {C_SURFACE} !important;
    border: 1px solid {C_BORDER} !important;
    border-radius: 6px !important;
    color: {C_TEXT} !important;
}}

/* ══════════════════════════════════════════════
   COMPONENTES HTML PERSONALIZADOS
══════════════════════════════════════════════ */
.page-title {{
    font-family: 'Syne', sans-serif;
    font-size: 28px;
    font-weight: 800;
    color: {C_TEXT};
    letter-spacing: -0.02em;
    margin-bottom: 2px;
}}
.page-sub {{
    font-family: 'DM Mono', monospace;
    font-size: 11px;
    letter-spacing: 0.1em;
    color: {C_MUTED};
    text-transform: uppercase;
    margin-bottom: 24px;
}}
.kpi-label {{
    font-family: 'DM Mono', monospace;
    font-size: 10px;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: {C_MUTED};
    margin-bottom: 4px;
}}
.kpi-value {{
    font-family: 'Syne', sans-serif;
    font-size: 36px;
    font-weight: 800;
    color: {C_TEXT};
    line-height: 1;
}}
.kpi-accent {{
    font-family: 'Syne', sans-serif;
    font-size: 36px;
    font-weight: 800;
    color: {C_MINT};
    line-height: 1;
}}
.section-label {{
    font-family: 'DM Mono', monospace;
    font-size: 10px;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: {C_MINT};
    margin-bottom: 12px;
    display: block;
}}
.card {{
    background: {C_SURFACE};
    border: 1px solid {C_BORDER};
    border-radius: 6px;
    padding: 20px;
    margin-bottom: 16px;
}}
.card-title {{
    font-family: 'Syne', sans-serif;
    font-size: 14px;
    font-weight: 700;
    color: {C_TEXT};
    margin-bottom: 8px;
}}
.card-body {{
    font-family: 'DM Sans', sans-serif;
    font-size: 13px;
    color: {C_MUTED};
    line-height: 1.6;
}}
.result-popular {{
    background: {C_MINT_DIM};
    border: 1px solid {C_MINT};
    border-radius: 6px;
    padding: 28px;
    text-align: center;
}}
.result-popular .r-label {{
    font-family: 'DM Mono', monospace;
    font-size: 10px;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: {C_MINT};
    margin-bottom: 8px;
}}
.result-popular .r-value {{
    font-family: 'Syne', sans-serif;
    font-size: 40px;
    font-weight: 800;
    color: {C_MINT};
    line-height: 1;
    margin-bottom: 6px;
}}
.result-popular .r-prob {{
    font-family: 'DM Mono', monospace;
    font-size: 13px;
    color: {C_TEXT};
}}
.result-not {{
    background: rgba(248, 81, 73, 0.08);
    border: 1px solid {C_RED};
    border-radius: 6px;
    padding: 28px;
    text-align: center;
}}
.result-not .r-label {{
    font-family: 'DM Mono', monospace;
    font-size: 10px;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: {C_RED};
    margin-bottom: 8px;
}}
.result-not .r-value {{
    font-family: 'Syne', sans-serif;
    font-size: 40px;
    font-weight: 800;
    color: {C_RED};
    line-height: 1;
    margin-bottom: 6px;
}}
.result-not .r-prob {{
    font-family: 'DM Mono', monospace;
    font-size: 13px;
    color: {C_TEXT};
}}
.divider {{
    border: none;
    border-top: 1px solid {C_BORDER};
    margin: 24px 0;
}}
.sidebar-brand {{
    font-family: 'Syne', sans-serif;
    font-size: 16px;
    font-weight: 800;
    color: {C_TEXT};
    letter-spacing: -0.01em;
}}
.sidebar-sub {{
    font-family: 'DM Mono', monospace;
    font-size: 9px;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: {C_MUTED};
}}
.sidebar-authors {{
    font-family: 'DM Sans', sans-serif;
    font-size: 11px;
    color: {C_MUTED};
    line-height: 1.7;
}}
.input-section-title {{
    font-family: 'DM Mono', monospace;
    font-size: 10px;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: {C_MINT};
    margin: 20px 0 12px 0;
    display: block;
    border-bottom: 1px solid {C_BORDER};
    padding-bottom: 6px;
}}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
#  MATPLOTLIB THEME
# ─────────────────────────────────────────────────────────────

plt.rcParams.update({
    "figure.facecolor":   C_BG,
    "axes.facecolor":     C_BG,
    "axes.edgecolor":     C_BORDER,
    "axes.labelcolor":    C_MUTED,
    "axes.titlecolor":    C_TEXT,
    "axes.titlesize":     11,
    "axes.labelsize":     10,
    "xtick.color":        C_MUTED,
    "ytick.color":        C_MUTED,
    "xtick.labelsize":    9,
    "ytick.labelsize":    9,
    "grid.color":         C_BORDER,
    "grid.linewidth":     0.6,
    "text.color":         C_TEXT,
    "font.family":        "monospace",
    "figure.dpi":         130,
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "axes.spines.left":   True,
    "axes.spines.bottom": True,
})

PALETTE = [C_MINT, "#58A6FF", C_AMBER, C_RED, "#BC8CFF"]


def _fig(w=8, h=4):
    fig, ax = plt.subplots(figsize=(w, h))
    fig.patch.set_facecolor(C_BG)
    ax.set_facecolor(C_BG)
    return fig, ax


# ─────────────────────────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("""
    <div style="padding: 8px 0 20px;">
        <div class="sidebar-brand">PlayStore ML</div>
        <div class="sidebar-sub">Popularity Predictor · UNAB</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f'<div style="border-top:1px solid {C_BORDER}; margin-bottom:20px;"></div>',
                unsafe_allow_html=True)

    pagina = st.radio(
        "",
        ["Overview",
         "Data & EDA",
         "Feature Engineering",
         "Dimensionality Reduction",
         "Models & Evaluation",
         "Prediction"],
        label_visibility="collapsed"
    )

    st.markdown(f'<div style="border-top:1px solid {C_BORDER}; margin: 24px 0 16px;"></div>',
                unsafe_allow_html=True)

    st.markdown("""
    <div class="sidebar-authors">
        Carlos S. Villabona Pinilla<br>
        Edwar A. Jimenez Rios<br><br>
        <span style="font-family:'DM Mono',monospace; font-size:9px;
              letter-spacing:.1em; text-transform:uppercase; color:#3DD68C;">
            Ing. Sistemas · UNAB
        </span>
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
#  CARGA Y ENTRENAMIENTO
# ─────────────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def _cargar():
    return cargar_y_preprocesar()

@st.cache_resource(show_spinner=False)
def _entrenar(n):
    return entrenar_modelos(cargar_y_preprocesar())

with st.spinner("Cargando datos..."):
    df = _cargar()

with st.spinner("Entrenando modelos..."):
    artefactos = _entrenar(df.shape[0])

modelos_fit   = artefactos["modelos"]
df_res        = artefactos["resultados"]
mejor_nombre  = df_res.loc[df_res["F1-Score"].idxmax(), "Modelo"]
mejor_modelo  = modelos_fit[mejor_nombre]


# ─────────────────────────────────────────────────────────────
#  PÁGINA: OVERVIEW
# ─────────────────────────────────────────────────────────────

if pagina == "Overview":
    st.markdown('<span class="section-label">2do Corte · Inteligencia Artificial</span>',
                unsafe_allow_html=True)
    st.markdown('<div class="page-title">Google Play Store</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-sub">Machine Learning · Popularity Prediction</div>',
                unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    metrics = [
        ("Apps analizadas",  f"{len(df):,}",                    False),
        ("Apps populares",   f"{df['Popular'].sum():,}",         True),
        ("Categorias",       f"{df['Category'].nunique()}",      False),
        ("Mejor F1-Score",   f"{df_res['F1-Score'].max():.4f}", True),
    ]
    for col, (lbl, val, accent) in zip([c1, c2, c3, c4], metrics):
        cls = "kpi-accent" if accent else "kpi-value"
        col.markdown(f"""
        <div class="card" style="text-align:left;">
            <div class="kpi-label">{lbl}</div>
            <div class="{cls}">{val}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<hr class="divider">', unsafe_allow_html=True)
    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown('<span class="section-label">Definicion del problema</span>',
                    unsafe_allow_html=True)
        st.markdown(f"""
        <div class="card">
            <div class="card-title">Clasificacion binaria supervisada</div>
            <div class="card-body">
                Se predice si una aplicacion superara las
                <span style="color:{C_MINT}; font-family:'DM Mono',monospace;">100,000 instalaciones</span>
                usando atributos como categoria, tipo, rating, resenas, tamano y precio.<br><br>
                <span style="font-family:'DM Mono',monospace; font-size:11px; color:{C_MINT};">
                    TARGET: Popular = (Installs > 100,000).astype(int)
                </span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown('<span class="section-label">Estructura del proyecto</span>',
                    unsafe_allow_html=True)
        st.code("""\
proyecto/
├── model.py          # Pipeline ML
├── app.py            # Streamlit UI
├── googleplaystore.csv
├── googleplaystore_user_reviews.csv
└── requirements.txt""", language="text")

    st.markdown('<hr class="divider">', unsafe_allow_html=True)
    st.markdown('<span class="section-label">Pipeline del proyecto</span>',
                unsafe_allow_html=True)

    pasos = [
        ("01", "Preprocesamiento",    "Limpieza, imputacion, correccion de tipos y outliers"),
        ("02", "EDA Refinado",        "Analisis univariado, bivariado y multivariado"),
        ("03", "Feature Engineering", "Log-transform, encoding categorico, StandardScaler"),
        ("04", "PCA",                 "Reduccion dimensional al 90% de varianza"),
        ("05", "Modelado",            "5 modelos supervisados con split 80/20 estratificado"),
        ("06", "Evaluacion",          "Accuracy, Precision, Recall, F1, AUC-ROC"),
    ]
    cols = st.columns(6)
    for col, (num, titulo, desc) in zip(cols, pasos):
        col.markdown(f"""
        <div class="card" style="padding:16px; min-height:130px;">
            <div style="font-family:'DM Mono',monospace; font-size:9px;
                        letter-spacing:.12em; color:{C_MINT}; margin-bottom:6px;">{num}</div>
            <div style="font-family:'Syne',sans-serif; font-size:13px;
                        font-weight:700; color:{C_TEXT}; margin-bottom:6px;">{titulo}</div>
            <div style="font-family:'DM Sans',sans-serif; font-size:11px;
                        color:{C_MUTED}; line-height:1.5;">{desc}</div>
        </div>
        """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
#  PÁGINA: DATA & EDA
# ─────────────────────────────────────────────────────────────

elif pagina == "Data & EDA":
    st.markdown('<span class="section-label">Analisis Exploratorio de Datos</span>',
                unsafe_allow_html=True)
    st.markdown('<div class="page-title">Data & EDA</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-sub">Diagnostico · Distribuciones · Relaciones</div>',
                unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["DATASET", "DISTRIBUCIONES", "CORRELACIONES"])

    with tab1:
        col1, col2 = st.columns([2, 1])
        with col1:
            st.markdown('<span class="section-label">Vista previa</span>', unsafe_allow_html=True)
            cols_show = ["App","Category","Rating","Reviews","Installs","Type","Price","Size_MB","Popular"]
            st.dataframe(df[cols_show].head(25), use_container_width=True)
        with col2:
            st.markdown('<span class="section-label">Calidad de datos</span>', unsafe_allow_html=True)
            nulos = df[["Rating","Reviews","Installs","Price","Size_MB"]].isnull().sum()
            st.dataframe(nulos.rename("Nulos post-limpieza"), use_container_width=True)
            st.markdown('<span class="section-label" style="margin-top:16px;">Estadisticas</span>',
                        unsafe_allow_html=True)
            st.dataframe(
                df[["Rating","Reviews","Installs","Price","Size_MB"]].describe().round(2),
                use_container_width=True
            )

    with tab2:
        col1, col2 = st.columns(2)
        with col1:
            fig, ax = _fig(6, 3.5)
            ax.hist(df["Rating"], bins=28, color=C_MINT, alpha=0.85, edgecolor=C_BG, linewidth=0.5)
            ax.axvline(df["Rating"].mean(), color=C_AMBER, linewidth=1.4,
                       linestyle="--", label=f"Media {df['Rating'].mean():.2f}")
            ax.set_xlabel("Rating"); ax.set_ylabel("Frecuencia")
            ax.set_title("Distribucion de Rating", pad=10)
            ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)
            plt.tight_layout(pad=0.5)
            st.pyplot(fig, use_container_width=True)

        with col2:
            top_cats = df["Category"].value_counts().head(10)
            fig, ax = _fig(6, 3.5)
            ax.barh(top_cats.index[::-1], top_cats.values[::-1],
                    color=C_MINT, alpha=0.85, height=0.65)
            ax.set_xlabel("Cantidad de Apps")
            ax.set_title("Top 10 Categorias", pad=10)
            ax.grid(axis="x", alpha=0.3)
            plt.tight_layout(pad=0.5)
            st.pyplot(fig, use_container_width=True)

        col3, col4 = st.columns(2)
        with col3:
            tc = df["Type"].value_counts()
            fig, ax = _fig(5, 3.5)
            wedges, texts, autos = ax.pie(
                tc.values, labels=tc.index,
                autopct="%1.1f%%",
                colors=[C_MINT, C_AMBER],
                wedgeprops={"edgecolor": C_BG, "linewidth": 2},
                textprops={"fontfamily": "monospace", "fontsize": 9, "color": C_TEXT},
                pctdistance=0.75,
            )
            for a in autos: a.set_color(C_BG); a.set_fontsize(9)
            ax.set_title("Free vs Paid", pad=10)
            plt.tight_layout(pad=0.5)
            st.pyplot(fig, use_container_width=True)

        with col4:
            pc = df["Popular"].value_counts().sort_index()
            fig, ax = _fig(5, 3.5)
            ax.bar(["No Popular", "Popular"], pc.values,
                   color=[C_MUTED, C_MINT], width=0.5, edgecolor=C_BG, linewidth=1)
            for i, v in enumerate(pc.values):
                ax.text(i, v + 40, f"{v:,}", ha="center", fontsize=9,
                        color=C_TEXT, fontfamily="monospace")
            ax.set_title("Target — Popular", pad=10)
            ax.set_ylabel("Cantidad"); ax.grid(axis="y", alpha=0.3)
            plt.tight_layout(pad=0.5)
            st.pyplot(fig, use_container_width=True)

        cat_rating = df.groupby("Category")["Rating"].mean().sort_values(ascending=False).head(15)
        fig, ax = _fig(10, 3.8)
        colors_bar = [C_MINT if v >= df["Rating"].mean() else C_MUTED for v in cat_rating.values]
        ax.bar(cat_rating.index, cat_rating.values, color=colors_bar, width=0.7,
               edgecolor=C_BG, linewidth=0.5)
        ax.axhline(df["Rating"].mean(), color=C_AMBER, linewidth=1.2,
                   linestyle="--", label=f"Media {df['Rating'].mean():.2f}")
        ax.set_xticklabels(cat_rating.index, rotation=40, ha="right", fontsize=8)
        ax.set_ylabel("Rating Promedio")
        ax.set_title("Rating Promedio por Categoria (Top 15)", pad=10)
        ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)
        plt.tight_layout(pad=0.5)
        st.pyplot(fig, use_container_width=True)

    with tab3:
        col1, col2 = st.columns(2)
        with col1:
            num_cols = ["Rating", "Reviews_log", "Installs_log", "Price", "Size_MB"]
            corr = df[num_cols].corr()
            fig, ax = _fig(6, 5)
            mask = np.triu(np.ones_like(corr, dtype=bool))
            sns.heatmap(corr, mask=mask, annot=True, fmt=".2f",
                        cmap="RdYlGn", center=0, linewidths=0.8,
                        linecolor=C_BG, ax=ax,
                        annot_kws={"size": 9, "color": C_TEXT},
                        cbar_kws={"shrink": 0.8})
            ax.set_title("Mapa de Correlaciones", pad=10)
            ax.tick_params(labelsize=8)
            plt.tight_layout(pad=0.5)
            st.pyplot(fig, use_container_width=True)

        with col2:
            fig, ax = _fig(6, 5)
            ax.scatter(np.log1p(df["Installs"]), df["Rating"],
                       alpha=0.12, s=6, color=C_MINT)
            ax.set_xlabel("log(Installs + 1)"); ax.set_ylabel("Rating")
            ax.set_title("Installs vs Rating", pad=10)
            corr_val = df["Rating"].corr(np.log1p(df["Installs"]))
            ax.text(0.04, 0.92, f"r = {corr_val:.3f}", transform=ax.transAxes,
                    fontsize=9, color=C_AMBER, fontfamily="monospace")
            ax.grid(alpha=0.2)
            plt.tight_layout(pad=0.5)
            st.pyplot(fig, use_container_width=True)


# ─────────────────────────────────────────────────────────────
#  PÁGINA: FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────

elif pagina == "Feature Engineering":
    st.markdown('<span class="section-label">Preparacion de Variables</span>',
                unsafe_allow_html=True)
    st.markdown('<div class="page-title">Feature Engineering</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-sub">Transformaciones · Encoding · Normalizacion</div>',
                unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<span class="section-label">Transformacion logaritmica</span>',
                    unsafe_allow_html=True)
        st.markdown(f"""
        <div class="card-body" style="margin-bottom:12px; color:{C_TEXT};">
            <code>Reviews_log = log1p(Reviews)</code><br>
            <code>Installs_log = log1p(Installs)</code><br><br>
            Reduce la asimetria extrema (skewness &gt; 20) de variables
            con distribucion de cola larga.
        </div>
        """, unsafe_allow_html=True)

        fig, axes = plt.subplots(2, 2, figsize=(7, 5))
        fig.patch.set_facecolor(C_BG)
        datos = [
            (df["Reviews"],      "Reviews — original",  C_RED),
            (df["Reviews_log"],  "Reviews — log1p",     C_MINT),
            (df["Installs"],     "Installs — original", C_RED),
            (df["Installs_log"], "Installs — log1p",    C_MINT),
        ]
        for ax, (serie, titulo, color) in zip(axes.flat, datos):
            ax.set_facecolor(C_BG)
            ax.hist(serie, bins=35, color=color, alpha=0.85, edgecolor=C_BG, linewidth=0.3)
            ax.set_title(titulo, fontsize=8, pad=4, color=C_TEXT)
            ax.tick_params(colors=C_MUTED, labelsize=7)
            for spine in ["top","right"]: ax.spines[spine].set_visible(False)
            ax.spines["left"].set_color(C_BORDER)
            ax.spines["bottom"].set_color(C_BORDER)
        plt.tight_layout(pad=0.6)
        st.pyplot(fig, use_container_width=True)

    with col2:
        st.markdown('<span class="section-label">Encoding categorico</span>',
                    unsafe_allow_html=True)
        st.markdown(f"""
        <div class="card">
            <table style="width:100%; font-family:'DM Sans',sans-serif;
                          font-size:13px; border-collapse:collapse;">
                <tr style="border-bottom:1px solid {C_BORDER};">
                    <th style="text-align:left; padding:8px 0; color:{C_MINT};">Variable</th>
                    <th style="text-align:left; padding:8px 0; color:{C_MINT};">Tecnica</th>
                    <th style="text-align:left; padding:8px 0; color:{C_MINT};">Razon</th>
                </tr>
                <tr>
                    <td style="padding:8px 0; color:{C_TEXT};">Type</td>
                    <td style="padding:8px 0; color:{C_TEXT};">Label Enc.</td>
                    <td style="padding:8px 0; color:{C_MUTED};">2 valores binarios</td>
                </tr>
                <tr>
                    <td style="padding:8px 0; color:{C_TEXT};">Content Rating</td>
                    <td style="padding:8px 0; color:{C_TEXT};">Label Enc.</td>
                    <td style="padding:8px 0; color:{C_MUTED};">Ordinal implicita</td>
                </tr>
                <tr>
                    <td style="padding:8px 0; color:{C_TEXT};">Category</td>
                    <td style="padding:8px 0; color:{C_TEXT};">One-Hot Enc.</td>
                    <td style="padding:8px 0; color:{C_MUTED};">33 categorias nominales</td>
                </tr>
            </table>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<span class="section-label" style="margin-top:8px;">Variable target</span>',
                    unsafe_allow_html=True)
        st.code("Popular = (Installs > 100_000).astype(int)", language="python")

        st.markdown('<span class="section-label">Normalizacion</span>', unsafe_allow_html=True)
        st.markdown(f"""
        <div class="card-body" style="color:{C_TEXT};">
            <b>StandardScaler</b> — media = 0, desviacion estandar = 1.<br>
            Requerido por PCA, KNN y Regresion Logistica.
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<hr class="divider">', unsafe_allow_html=True)
        c1c, c2c, c3c = st.columns(3)
        for col, (lbl, val) in zip(
            [c1c, c2c, c3c],
            [("Num. features", len(artefactos["num_features"])),
             ("Dummies cat.",  len(artefactos["cat_dummies"])),
             ("Total",         len(artefactos["feature_cols"]))]
        ):
            col.metric(lbl, val)


# ─────────────────────────────────────────────────────────────
#  PÁGINA: DIMENSIONALITY REDUCTION
# ─────────────────────────────────────────────────────────────

elif pagina == "Dimensionality Reduction":
    st.markdown('<span class="section-label">Reduccion Dimensional</span>',
                unsafe_allow_html=True)
    st.markdown('<div class="page-title">PCA</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-sub">Principal Component Analysis · 90% varianza</div>',
                unsafe_allow_html=True)

    n_orig  = len(artefactos["feature_cols"])
    n_comp  = artefactos["n_comp"]
    reduccion = (1 - n_comp / n_orig) * 100

    c1, c2, c3, c4 = st.columns(4)
    for col, (lbl, val, acc) in zip(
        [c1, c2, c3, c4],
        [("Features originales", n_orig,              False),
         ("Componentes PCA",     n_comp,              True),
         ("Reduccion",           f"{reduccion:.0f}%", False),
         ("Varianza conservada", "90%",               True)]
    ):
        cls = "kpi-accent" if acc else "kpi-value"
        col.markdown(f"""
        <div class="card">
            <div class="kpi-label">{lbl}</div>
            <div class="{cls}">{val}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<hr class="divider">', unsafe_allow_html=True)
    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<span class="section-label">Varianza explicada acumulada</span>',
                    unsafe_allow_html=True)
        va = artefactos["varianza_acum"]
        fig, ax = _fig(6, 3.8)
        ax.plot(range(1, len(va)+1), va, color=C_MINT, linewidth=1.8)
        ax.fill_between(range(1, len(va)+1), va, alpha=0.08, color=C_MINT)
        ax.axhline(0.90, color=C_AMBER, linewidth=1, linestyle="--", label="90% varianza")
        ax.axhline(0.95, color=C_RED,   linewidth=1, linestyle=":",  label="95% varianza")
        ax.axvline(n_comp, color=C_MINT, linewidth=1, linestyle=":", label=f"n = {n_comp}")
        ax.set_xlabel("N de Componentes"); ax.set_ylabel("Varianza Acumulada")
        ax.legend(fontsize=8); ax.grid(alpha=0.2)
        plt.tight_layout(pad=0.5)
        st.pyplot(fig, use_container_width=True)

    with col2:
        st.markdown('<span class="section-label">Proyeccion 2D — PC1 vs PC2</span>',
                    unsafe_allow_html=True)
        pca_2d = PCA(n_components=2, random_state=42)
        X_2d   = pca_2d.fit_transform(artefactos["X_scaled"])
        y_arr  = artefactos["y"].values
        fig, ax = _fig(6, 3.8)
        for clase, color, lbl, alpha in [(0, C_MUTED, "No Popular", 0.18),
                                          (1, C_MINT,  "Popular",    0.35)]:
            mask = y_arr == clase
            ax.scatter(X_2d[mask, 0], X_2d[mask, 1], c=color, alpha=alpha, s=5, label=lbl)
        ax.set_xlabel(f"PC1 — {pca_2d.explained_variance_ratio_[0]*100:.1f}%")
        ax.set_ylabel(f"PC2 — {pca_2d.explained_variance_ratio_[1]*100:.1f}%")
        ax.legend(fontsize=8, markerscale=3); ax.grid(alpha=0.2)
        plt.tight_layout(pad=0.5)
        st.pyplot(fig, use_container_width=True)

    st.markdown(f"""
    <div class="card">
        <div class="card-title">Justificacion</div>
        <div class="card-body">
            Con {n_orig} features (incluyendo dummies de Category), el espacio dimensional es alto.
            PCA reduce a <span style="color:{C_MINT}; font-family:'DM Mono',monospace;">{n_comp} componentes</span>
            conservando el 90% de la informacion, mejorando la eficiencia computacional
            y eliminando ruido sin perdida de poder predictivo significativo.
        </div>
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
#  PÁGINA: MODELS & EVALUATION
# ─────────────────────────────────────────────────────────────

elif pagina == "Models & Evaluation":
    st.markdown('<span class="section-label">Machine Learning Supervisado</span>',
                unsafe_allow_html=True)
    st.markdown('<div class="page-title">Models & Evaluation</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-sub">5 Clasificadores · Split 80/20 estratificado</div>',
                unsafe_allow_html=True)

    st.markdown('<span class="section-label">Comparacion de metricas</span>',
                unsafe_allow_html=True)
    df_show = df_res.copy()
    df_show.insert(0, "  ", df_show["Modelo"].apply(
        lambda x: "BEST" if x == mejor_nombre else ""
    ))
    st.dataframe(df_show.set_index("Modelo"), use_container_width=True)

    st.markdown('<hr class="divider">', unsafe_allow_html=True)
    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<span class="section-label">F1-Score vs Accuracy</span>',
                    unsafe_allow_html=True)
        x = np.arange(len(df_res)); w = 0.35
        fig, ax = _fig(6, 3.8)
        ax.bar(x - w/2, df_res["Accuracy"], w, label="Accuracy",
               color=C_MUTED,  alpha=0.85, edgecolor=C_BG, linewidth=0.5)
        ax.bar(x + w/2, df_res["F1-Score"], w, label="F1-Score",
               color=C_MINT, alpha=0.85, edgecolor=C_BG, linewidth=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(df_res["Modelo"], rotation=18, ha="right", fontsize=8)
        ax.set_ylim(0.5, 1.05)
        ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.25)
        plt.tight_layout(pad=0.5)
        st.pyplot(fig, use_container_width=True)

    with col2:
        st.markdown('<span class="section-label">Curvas ROC</span>', unsafe_allow_html=True)
        fig, ax = _fig(6, 3.8)
        for (nombre, modelo), color in zip(modelos_fit.items(), PALETTE):
            y_prob = modelo.predict_proba(artefactos["X_test"])[:, 1]
            fpr, tpr, _ = roc_curve(artefactos["y_test"], y_prob)
            auc = roc_auc_score(artefactos["y_test"], y_prob)
            lw  = 2.0 if nombre == mejor_nombre else 1.0
            ax.plot(fpr, tpr, color=color, linewidth=lw,
                    label=f"{nombre.split()[0]} ({auc:.3f})")
        ax.plot([0,1],[0,1], color=C_BORDER, linewidth=0.8, linestyle="--")
        ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
        ax.legend(fontsize=7.5, loc="lower right"); ax.grid(alpha=0.2)
        plt.tight_layout(pad=0.5)
        st.pyplot(fig, use_container_width=True)

    st.markdown('<span class="section-label">Matrices de confusion</span>',
                unsafe_allow_html=True)
    cols_cm = st.columns(5)
    for col_st, (nombre, modelo) in zip(cols_cm, modelos_fit.items()):
        with col_st:
            y_pred = modelo.predict(artefactos["X_test"])
            cm = confusion_matrix(artefactos["y_test"], y_pred)
            fig, ax = plt.subplots(figsize=(2.8, 2.4))
            fig.patch.set_facecolor(C_BG); ax.set_facecolor(C_BG)
            sns.heatmap(cm, annot=True, fmt="d",
                        cmap="Greens" if nombre == mejor_nombre else "Greys",
                        ax=ax, linewidths=0.8, linecolor=C_BG,
                        xticklabels=["0","1"], yticklabels=["0","1"],
                        annot_kws={"size": 10, "color": C_TEXT}, cbar=False)
            title_color = C_MINT if nombre == mejor_nombre else C_MUTED
            ax.set_title(nombre.replace(" ", "\n"), fontsize=7.5,
                         color=title_color, pad=4, fontfamily="monospace")
            ax.tick_params(colors=C_MUTED, labelsize=7)
            st.pyplot(fig, use_container_width=True)

    if hasattr(mejor_modelo, "feature_importances_"):
        st.markdown('<hr class="divider">', unsafe_allow_html=True)
        st.markdown(f'<span class="section-label">Importancia de features — {mejor_nombre}</span>',
                    unsafe_allow_html=True)
        imp = pd.Series(
            mejor_modelo.feature_importances_,
            index=artefactos["feature_cols"]
        ).sort_values(ascending=False).head(12)
        fig, ax = _fig(10, 3.5)
        colors_imp = [C_MINT if i == 0 else C_MUTED for i in range(len(imp))]
        ax.barh(imp.index[::-1], imp.values[::-1],
                color=colors_imp[::-1], height=0.6, edgecolor=C_BG, linewidth=0.4)
        ax.set_xlabel("Importancia"); ax.grid(axis="x", alpha=0.2)
        plt.tight_layout(pad=0.5)
        st.pyplot(fig, use_container_width=True)


# ─────────────────────────────────────────────────────────────
#  PÁGINA: PREDICTION
# ─────────────────────────────────────────────────────────────

elif pagina == "Prediction":
    st.markdown('<span class="section-label">Inferencia en tiempo real</span>',
                unsafe_allow_html=True)
    st.markdown('<div class="page-title">Popularity Predictor</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-sub">Configura los atributos · Ejecuta el modelo</div>',
                unsafe_allow_html=True)

    col_form, col_result = st.columns([1, 1], gap="large")

    with col_form:

        st.markdown('<span class="input-section-title">Atributos de la App</span>',
                    unsafe_allow_html=True)

        categoria = st.selectbox(
            "Categoria",
            sorted(df["Category"].unique()),
            help="Selecciona la categoria de la app"
        )
        tipo = st.selectbox(
            "Tipo",
            ["Free", "Paid"],
            help="Indica si la app es gratuita o de pago"
        )
        rating = st.slider(
            "Rating",
            min_value=1.0, max_value=5.0, value=4.2, step=0.1,
            format="%.1f"
        )
        reviews = st.number_input(
            "Numero de resenas",
            min_value=0, max_value=10_000_000,
            value=5000, step=500
        )
        size_mb = st.slider(
            "Tamano (MB)",
            min_value=0.1, max_value=100.0, value=15.0, step=0.5,
            format="%.1f"
        )
        price = st.number_input(
            "Precio (USD)",
            min_value=0.0, max_value=400.0,
            value=0.0, step=0.99, format="%.2f"
        )
        content_rating = st.selectbox(
            "Content Rating",
            sorted(df["Content Rating"].unique()),
            help="Clasificacion de contenido de la app"
        )

        st.markdown('<span class="input-section-title">Modelo de ML</span>',
                    unsafe_allow_html=True)

        modelo_elegido = st.selectbox(
            "Selecciona el modelo",
            list(modelos_fit.keys()),
            index=list(modelos_fit.keys()).index(mejor_nombre)
        )

        st.markdown("<br>", unsafe_allow_html=True)
        ejecutar = st.button("EJECUTAR PREDICCION")

    with col_result:
        st.markdown('<span class="section-label">Resultado</span>', unsafe_allow_html=True)

        if ejecutar:
            resultado = predecir(
                artefactos     = artefactos,
                nombre_modelo  = modelo_elegido,
                categoria      = categoria,
                tipo           = tipo,
                rating         = rating,
                reviews        = int(reviews),
                size_mb        = size_mb,
                price          = price,
                content_rating = content_rating,
            )

            prob_pop    = resultado["prob_popular"]    * 100
            prob_no_pop = resultado["prob_no_popular"] * 100

            if resultado["prediccion"] == 1:
                st.markdown(f"""
                <div class="result-popular">
                    <div class="r-label">Clasificacion del modelo</div>
                    <div class="r-value">POPULAR</div>
                    <div class="r-prob">Probabilidad: {prob_pop:.1f}%</div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="result-not">
                    <div class="r-label">Clasificacion del modelo</div>
                    <div class="r-value">NO POPULAR</div>
                    <div class="r-prob">Probabilidad: {prob_no_pop:.1f}%</div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown('<hr class="divider">', unsafe_allow_html=True)
            st.markdown('<span class="section-label">Distribucion de probabilidad</span>',
                        unsafe_allow_html=True)

            fig, ax = _fig(5, 2.2)
            bars = ax.barh(["No Popular", "Popular"], [prob_no_pop, prob_pop],
                           color=[C_MUTED, C_MINT], height=0.4,
                           edgecolor=C_BG, linewidth=0.5)
            ax.set_xlim(0, 110)
            ax.axvline(50, color=C_BORDER, linewidth=0.8, linestyle="--")
            for bar, v in zip(bars, [prob_no_pop, prob_pop]):
                ax.text(v + 1.5, bar.get_y() + bar.get_height()/2,
                        f"{v:.1f}%", va="center", fontsize=11,
                        color=C_TEXT, fontfamily="monospace")
            ax.set_xlabel("Probabilidad (%)")
            ax.grid(axis="x", alpha=0.2)
            plt.tight_layout(pad=0.5)
            st.pyplot(fig, use_container_width=True)

            st.markdown('<span class="section-label">Parametros utilizados</span>',
                        unsafe_allow_html=True)
            resumen = {
                "Categoria":    categoria,
                "Tipo":         tipo,
                "Rating":       f"{rating:.1f}",
                "Resenas":      f"{int(reviews):,}",
                "Tamano":       f"{size_mb:.1f} MB",
                "Precio":       f"${price:.2f}",
                "Modelo":       modelo_elegido,
            }
            st.dataframe(
                pd.DataFrame.from_dict(resumen, orient="index", columns=["Valor"]),
                use_container_width=True
            )

        else:
            st.markdown(f"""
            <div class="card" style="text-align:center; padding:56px 20px; margin-top:20px;">
                <div style="font-family:'DM Mono',monospace; font-size:12px;
                            color:{C_MUTED}; letter-spacing:.06em; line-height:2;">
                    Configura los atributos a la izquierda<br>
                    y presiona<br>
                    <span style="color:{C_MINT}; font-weight:700;">
                        EJECUTAR PREDICCION
                    </span>
                </div>
            </div>
            """, unsafe_allow_html=True)