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
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix, roc_curve, roc_auc_score

from model import cargar_y_preprocesar, entrenar_modelos, predecir

# ─────────────────────────────────────────────────────────────
#  PALETA Y CONFIGURACIÓN
# ─────────────────────────────────────────────────────────────

C_BG       = "#0E1117"   # fondo general
C_SURFACE  = "#161B22"   # cards / sidebar
C_BORDER   = "#21262D"   # bordes sutiles
C_MINT     = "#3DD68C"   # acento primario — verde menta
C_MINT_DIM = "#1A4731"   # acento tenue
C_TEXT     = "#E6EDF3"   # texto principal
C_MUTED    = "#6E7681"   # texto secundario
C_WHITE    = "#FFFFFF"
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

/* ── Reset y fondo ── */
html, body, [class*="css"] {{
    font-family: 'DM Sans', sans-serif;
    background-color: {C_BG};
    color: {C_TEXT};
}}
.stApp {{ background-color: {C_BG}; }}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {{
    background-color: {C_SURFACE} !important;
    border-right: 1px solid {C_BORDER};
}}
section[data-testid="stSidebar"] * {{
    font-family: 'DM Sans', sans-serif !important;
}}

/* ── Radio nav ── */
div[role="radiogroup"] label {{
    font-family: 'DM Mono', monospace !important;
    font-size: 12px !important;
    letter-spacing: 0.04em;
    color: {C_MUTED} !important;
    padding: 6px 0;
    transition: color .2s;
}}
div[role="radiogroup"] label:hover {{
    color: {C_MINT} !important;
}}
div[role="radiogroup"] label[data-baseweb="radio"] span:first-child {{
    border-color: {C_BORDER} !important;
}}

/* ── Métricas ── */
[data-testid="metric-container"] {{
    background: {C_SURFACE};
    border: 1px solid {C_BORDER};
    border-radius: 6px;
    padding: 18px 20px;
}}
[data-testid="metric-container"] label {{
    font-family: 'DM Mono', monospace !important;
    font-size: 10px !important;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: {C_MUTED} !important;
}}
[data-testid="metric-container"] [data-testid="stMetricValue"] {{
    font-family: 'Syne', sans-serif !important;
    font-size: 32px !important;
    font-weight: 700;
    color: {C_TEXT} !important;
}}

/* ── Botón principal ── */
.stButton > button {{
    background: {C_MINT};
    color: #0E1117;
    font-family: 'DM Mono', monospace;
    font-size: 11px;
    font-weight: 500;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    border: none;
    border-radius: 4px;
    padding: 12px 0;
    width: 100%;
    transition: opacity .2s;
}}
.stButton > button:hover {{ opacity: 0.85; }}

/* ── Inputs ── */
.stSelectbox > div > div,
.stNumberInput input,
.stSlider {{ color: {C_TEXT} !important; }}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {{
    background: transparent;
    border-bottom: 1px solid {C_BORDER};
    gap: 0;
}}
.stTabs [data-baseweb="tab"] {{
    font-family: 'DM Mono', monospace;
    font-size: 11px;
    letter-spacing: 0.06em;
    color: {C_MUTED};
    background: transparent;
    border-radius: 0;
    padding: 10px 20px;
    border-bottom: 2px solid transparent;
}}
.stTabs [aria-selected="true"] {{
    color: {C_MINT} !important;
    border-bottom: 2px solid {C_MINT} !important;
    background: transparent !important;
}}

/* ── DataFrames ── */
.stDataFrame {{ border: 1px solid {C_BORDER}; border-radius: 6px; }}

/* ── Componentes custom ── */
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
.best-badge {{
    display: inline-block;
    background: {C_MINT_DIM};
    border: 1px solid {C_MINT};
    border-radius: 3px;
    font-family: 'DM Mono', monospace;
    font-size: 9px;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: {C_MINT};
    padding: 2px 7px;
    margin-left: 8px;
    vertical-align: middle;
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
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────
#  MATPLOTLIB THEME
# ─────────────────────────────────────────────────────────────

plt.rcParams.update({
    "figure.facecolor":  C_BG,
    "axes.facecolor":    C_BG,
    "axes.edgecolor":    C_BORDER,
    "axes.labelcolor":   C_MUTED,
    "axes.titlecolor":   C_TEXT,
    "axes.titlesize":    11,
    "axes.labelsize":    10,
    "xtick.color":       C_MUTED,
    "ytick.color":       C_MUTED,
    "xtick.labelsize":   9,
    "ytick.labelsize":   9,
    "grid.color":        C_BORDER,
    "grid.linewidth":    0.6,
    "text.color":        C_TEXT,
    "font.family":       "monospace",
    "figure.dpi":        130,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.spines.left":  True,
    "axes.spines.bottom":True,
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

with st.spinner("Loading pipeline..."):
    df = _cargar()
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
        ("Categorías",       f"{df['Category'].nunique()}",      False),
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
        st.markdown('<span class="section-label">Definición del problema</span>',
                    unsafe_allow_html=True)
        st.markdown(f"""
        <div class="card">
            <div class="card-title">Clasificación binaria supervisada</div>
            <div class="card-body">
                Se predice si una aplicación superará las
                <span style="color:{C_MINT}; font-family:'DM Mono',monospace;">100,000 instalaciones</span>
                usando atributos como categoría, tipo, rating, reseñas, tamaño y precio.<br><br>
                <span style="font-family:'DM Mono',monospace; font-size:11px;">
                    TARGET → Popular = (Installs &gt; 100,000).astype(int)
                </span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown('<span class="section-label">Estructura del proyecto</span>',
                    unsafe_allow_html=True)
        st.code("""\
[dir] proyecto/
├── model.py          # Pipeline ML
├── app.py            # Streamlit UI
├── googleplaystore.csv
├── googleplaystore_user_reviews.csv
└── requirements.txt""", language="text")

    st.markdown('<hr class="divider">', unsafe_allow_html=True)
    st.markdown('<span class="section-label">Pipeline del proyecto</span>',
                unsafe_allow_html=True)

    pasos = [
        ("01", "Preprocesamiento",       "Limpieza, imputación, corrección de tipos y outliers"),
        ("02", "EDA Refinado",           "Análisis univariado, bivariado y multivariado"),
        ("03", "Feature Engineering",    "Log-transform, encoding categórico, StandardScaler"),
        ("04", "PCA",                    "Reducción dimensional al 90% de varianza"),
        ("05", "Modelado",               "5 modelos supervisados con split 80/20 estratificado"),
        ("06", "Evaluación",             "Accuracy, Precision, Recall, F1, AUC-ROC"),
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
    st.markdown('<span class="section-label">Análisis Exploratorio de Datos</span>',
                unsafe_allow_html=True)
    st.markdown('<div class="page-title">Data & EDA</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-sub">Diagnóstico · Distribuciones · Relaciones</div>',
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
            st.markdown('<span class="section-label" style="margin-top:16px;">Estadísticas</span>',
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
            ax.set_title("Distribución de Rating", pad=10)
            ax.legend(fontsize=8)
            ax.grid(axis="y", alpha=0.3)
            plt.tight_layout(pad=0.5)
            st.pyplot(fig, use_container_width=True)

        with col2:
            top_cats = df["Category"].value_counts().head(10)
            fig, ax = _fig(6, 3.5)
            bars = ax.barh(top_cats.index[::-1], top_cats.values[::-1],
                           color=C_MINT, alpha=0.85, height=0.65)
            ax.set_xlabel("Cantidad de Apps")
            ax.set_title("Top 10 Categorías", pad=10)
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
            labels_pc = ["No Popular", "Popular"]
            fig, ax = _fig(5, 3.5)
            ax.bar(labels_pc, pc.values, color=[C_MUTED, C_MINT],
                   width=0.5, edgecolor=C_BG, linewidth=1)
            for i, v in enumerate(pc.values):
                ax.text(i, v + 40, f"{v:,}", ha="center", fontsize=9,
                        color=C_TEXT, fontfamily="monospace")
            ax.set_title("Distribución Target — Popular", pad=10)
            ax.set_ylabel("Cantidad")
            ax.grid(axis="y", alpha=0.3)
            plt.tight_layout(pad=0.5)
            st.pyplot(fig, use_container_width=True)

        # Rating por categoría
        cat_rating = df.groupby("Category")["Rating"].mean().sort_values(ascending=False).head(15)
        fig, ax = _fig(10, 3.8)
        colors_bar = [C_MINT if v >= df["Rating"].mean() else C_MUTED for v in cat_rating.values]
        ax.bar(cat_rating.index, cat_rating.values, color=colors_bar,
               width=0.7, edgecolor=C_BG, linewidth=0.5)
        ax.axhline(df["Rating"].mean(), color=C_AMBER, linewidth=1.2,
                   linestyle="--", label=f"Media {df['Rating'].mean():.2f}")
        ax.set_xticklabels(cat_rating.index, rotation=40, ha="right", fontsize=8)
        ax.set_ylabel("Rating Promedio")
        ax.set_title("Rating Promedio por Categoría (Top 15)", pad=10)
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)
        plt.tight_layout(pad=0.5)
        st.pyplot(fig, use_container_width=True)

    with tab3:
        col1, col2 = st.columns(2)

        with col1:
            num_cols = ["Rating", "Reviews_log", "Installs_log", "Price", "Size_MB"]
            corr = df[num_cols].corr()
            fig, ax = _fig(6, 5)
            mask = np.triu(np.ones_like(corr, dtype=bool))
            sns.heatmap(
                corr, mask=mask, annot=True, fmt=".2f",
                cmap="RdYlGn", center=0, linewidths=0.8,
                linecolor=C_BG, ax=ax,
                annot_kws={"size": 9, "color": C_TEXT},
                cbar_kws={"shrink": 0.8},
            )
            ax.set_title("Mapa de Correlaciones", pad=10)
            ax.tick_params(labelsize=8)
            plt.tight_layout(pad=0.5)
            st.pyplot(fig, use_container_width=True)

        with col2:
            fig, ax = _fig(6, 5)
            ax.scatter(
                np.log1p(df["Installs"]), df["Rating"],
                alpha=0.12, s=6, color=C_MINT,
            )
            ax.set_xlabel("log(Installs + 1)")
            ax.set_ylabel("Rating")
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
    st.markdown('<span class="section-label">Preparación de Variables</span>',
                unsafe_allow_html=True)
    st.markdown('<div class="page-title">Feature Engineering</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-sub">Transformaciones · Encoding · Normalización</div>',
                unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<span class="section-label">Transformación logarítmica</span>',
                    unsafe_allow_html=True)
        st.markdown(f"""
        <div class="card-body" style="margin-bottom:12px;">
            <code style="font-size:11px; color:{C_MINT};">Reviews_log = log1p(Reviews)</code><br>
            <code style="font-size:11px; color:{C_MINT};">Installs_log = log1p(Installs)</code><br><br>
            Reduce la asimetría extrema (skewness > 20) de variables
            con distribución de cola larga.
        </div>
        """, unsafe_allow_html=True)

        fig, axes = plt.subplots(2, 2, figsize=(7, 5))
        fig.patch.set_facecolor(C_BG)
        datos = [
            (df["Reviews"],      "Reviews — original",    C_RED),
            (df["Reviews_log"],  "Reviews — log1p",       C_MINT),
            (df["Installs"],     "Installs — original",   C_RED),
            (df["Installs_log"], "Installs — log1p",      C_MINT),
        ]
        for ax, (serie, titulo, color) in zip(axes.flat, datos):
            ax.set_facecolor(C_BG)
            ax.hist(serie, bins=35, color=color, alpha=0.85,
                    edgecolor=C_BG, linewidth=0.3)
            ax.set_title(titulo, fontsize=8, pad=4)
            ax.tick_params(colors=C_MUTED, labelsize=7)
            for spine in ["top","right"]:
                ax.spines[spine].set_visible(False)
            ax.spines["left"].set_color(C_BORDER)
            ax.spines["bottom"].set_color(C_BORDER)
        plt.tight_layout(pad=0.6)
        st.pyplot(fig, use_container_width=True)

    with col2:
        st.markdown('<span class="section-label">Encoding categórico</span>',
                    unsafe_allow_html=True)
        st.markdown(f"""
        <div class="card">
            <table style="width:100%; font-family:'DM Mono',monospace;
                          font-size:11px; border-collapse:collapse;">
                <tr style="color:{C_MUTED}; border-bottom:1px solid {C_BORDER};">
                    <th style="text-align:left; padding:6px 0;">Variable</th>
                    <th style="text-align:left; padding:6px 0;">Técnica</th>
                    <th style="text-align:left; padding:6px 0;">Razón</th>
                </tr>
                <tr style="color:{C_TEXT};">
                    <td style="padding:6px 0; color:{C_MINT};">Type</td>
                    <td style="padding:6px 0;">Label Enc.</td>
                    <td style="padding:6px 0; color:{C_MUTED};">2 valores binarios</td>
                </tr>
                <tr style="color:{C_TEXT};">
                    <td style="padding:6px 0; color:{C_MINT};">Content Rating</td>
                    <td style="padding:6px 0;">Label Enc.</td>
                    <td style="padding:6px 0; color:{C_MUTED};">Ordinal implícita</td>
                </tr>
                <tr style="color:{C_TEXT};">
                    <td style="padding:6px 0; color:{C_MINT};">Category</td>
                    <td style="padding:6px 0;">One-Hot Enc.</td>
                    <td style="padding:6px 0; color:{C_MUTED};">33 cats. nominales</td>
                </tr>
            </table>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<span class="section-label" style="margin-top:8px;">Variable target</span>',
                    unsafe_allow_html=True)
        st.code("Popular = (Installs > 100_000).astype(int)", language="python")

        st.markdown('<span class="section-label">Normalización — StandardScaler</span>',
                    unsafe_allow_html=True)
        st.markdown(f"""
        <div class="card-body">
            Estandariza a media = 0 y desviación estándar = 1.
            Requerido por PCA, KNN y Regresión Logística.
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
    st.markdown('<span class="section-label">Reducción Dimensional</span>',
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
        [("Features originales", n_orig,          False),
         ("Componentes PCA",     n_comp,           True),
         ("Reducción",           f"{reduccion:.0f}%", False),
         ("Varianza conservada", "90%",            True)]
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
        ax.axhline(0.90, color=C_AMBER, linewidth=1, linestyle="--",
                   label="90% varianza")
        ax.axhline(0.95, color=C_RED,   linewidth=1, linestyle=":",
                   label="95% varianza")
        ax.axvline(n_comp, color=C_MINT, linewidth=1, linestyle=":",
                   label=f"n = {n_comp}")
        ax.set_xlabel("N° Componentes"); ax.set_ylabel("Varianza Acumulada")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
        plt.tight_layout(pad=0.5)
        st.pyplot(fig, use_container_width=True)

    with col2:
        st.markdown('<span class="section-label">Proyección 2D — PC1 vs PC2</span>',
                    unsafe_allow_html=True)
        pca_2d = PCA(n_components=2, random_state=42)
        X_2d   = pca_2d.fit_transform(artefactos["X_scaled"])
        y_arr  = artefactos["y"].values
        fig, ax = _fig(6, 3.8)
        for clase, color, lbl, alpha in [(0, C_MUTED, "No Popular", 0.18),
                                          (1, C_MINT,  "Popular",    0.35)]:
            mask = y_arr == clase
            ax.scatter(X_2d[mask, 0], X_2d[mask, 1],
                       c=color, alpha=alpha, s=5, label=lbl)
        ax.set_xlabel(f"PC1 — {pca_2d.explained_variance_ratio_[0]*100:.1f}%")
        ax.set_ylabel(f"PC2 — {pca_2d.explained_variance_ratio_[1]*100:.1f}%")
        ax.legend(fontsize=8, markerscale=3)
        ax.grid(alpha=0.2)
        plt.tight_layout(pad=0.5)
        st.pyplot(fig, use_container_width=True)

    st.markdown(f"""
    <div class="card">
        <div class="card-title">Justificación</div>
        <div class="card-body">
            Con {n_orig} features (incluyendo dummies de Category), el espacio dimensional es alto
            y existen relaciones de multicolinealidad. PCA reduce a
            <span style="color:{C_MINT}; font-family:'DM Mono',monospace;">{n_comp} componentes</span>
            conservando el 90% de la información, mejorando la eficiencia computacional
            y eliminando ruido sin pérdida de poder predictivo significativo.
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

    # Tabla de resultados
    st.markdown('<span class="section-label">Comparación de métricas</span>',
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
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.25)
        plt.tight_layout(pad=0.5)
        st.pyplot(fig, use_container_width=True)

    with col2:
        st.markdown('<span class="section-label">Curvas ROC</span>',
                    unsafe_allow_html=True)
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
        ax.legend(fontsize=7.5, loc="lower right")
        ax.grid(alpha=0.2)
        plt.tight_layout(pad=0.5)
        st.pyplot(fig, use_container_width=True)

    # Matrices de confusión
    st.markdown('<span class="section-label">Matrices de confusión</span>',
                unsafe_allow_html=True)
    cols_cm = st.columns(5)
    for col_st, (nombre, modelo) in zip(cols_cm, modelos_fit.items()):
        with col_st:
            y_pred = modelo.predict(artefactos["X_test"])
            cm = confusion_matrix(artefactos["y_test"], y_pred)
            fig, ax = plt.subplots(figsize=(2.8, 2.4))
            fig.patch.set_facecolor(C_BG)
            ax.set_facecolor(C_BG)
            sns.heatmap(
                cm, annot=True, fmt="d",
                cmap="Greens" if nombre == mejor_nombre else "Greys",
                ax=ax, linewidths=0.8, linecolor=C_BG,
                xticklabels=["0","1"], yticklabels=["0","1"],
                annot_kws={"size": 10, "color": C_TEXT},
                cbar=False,
            )
            is_best = nombre == mejor_nombre
            title_color = C_MINT if is_best else C_MUTED
            short = nombre.replace(" ","\\n")
            ax.set_title(
                nombre.replace(" ", "\n"),
                fontsize=7.5, color=title_color, pad=4,
                fontfamily="monospace"
            )
            ax.tick_params(colors=C_MUTED, labelsize=7)
            st.pyplot(fig, use_container_width=True)

    # Feature importance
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
        ax.set_xlabel("Importancia")
        ax.grid(axis="x", alpha=0.2)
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
        st.markdown('<span class="section-label">Atributos de la app</span>',
                    unsafe_allow_html=True)

        categoria      = st.selectbox("Categoría",       sorted(df["Category"].unique()))
        tipo           = st.selectbox("Tipo",            ["Free", "Paid"])
        rating         = st.slider("Rating",             1.0, 5.0, 4.2, 0.1,
                                   format="%.1f")
        reviews        = st.number_input("Número de reseñas", 0, 10_000_000, 5000, 500)
        size_mb        = st.slider("Tamaño (MB)",        0.1, 100.0, 15.0, 0.5,
                                   format="%.1f MB")
        price          = st.number_input("Precio (USD)", 0.0, 400.0, 0.0, 0.99,
                                         format="%.2f")
        content_rating = st.selectbox("Content Rating",  sorted(df["Content Rating"].unique()))

        st.markdown('<span class="section-label" style="margin-top:8px;">Modelo</span>',
                    unsafe_allow_html=True)
        modelo_elegido = st.selectbox(
            "", list(modelos_fit.keys()),
            index=list(modelos_fit.keys()).index(mejor_nombre),
            label_visibility="collapsed"
        )

        ejecutar = st.button("EJECUTAR PREDICCIÓN")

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
                    <div class="r-label">Clasificación</div>
                    <div class="r-value">POPULAR</div>
                    <div class="r-prob">Probabilidad: {prob_pop:.1f}%</div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="result-not">
                    <div class="r-label">Clasificación</div>
                    <div class="r-value">NO POPULAR</div>
                    <div class="r-prob">Probabilidad: {prob_no_pop:.1f}%</div>
                </div>
                """, unsafe_allow_html=True)

            # Barra de probabilidad
            st.markdown('<hr class="divider">', unsafe_allow_html=True)
            st.markdown('<span class="section-label">Distribución de probabilidad</span>',
                        unsafe_allow_html=True)
            fig, ax = _fig(5, 2.2)
            labels_b = ["No Popular", "Popular"]
            vals_b   = [prob_no_pop, prob_pop]
            colors_b = [C_MUTED, C_MINT]
            bars = ax.barh(labels_b, vals_b, color=colors_b,
                           height=0.4, edgecolor=C_BG, linewidth=0.5)
            ax.set_xlim(0, 105)
            ax.axvline(50, color=C_BORDER, linewidth=0.8, linestyle="--")
            for bar, v in zip(bars, vals_b):
                ax.text(v + 1, bar.get_y() + bar.get_height()/2,
                        f"{v:.1f}%", va="center", fontsize=10,
                        color=C_TEXT, fontfamily="monospace")
            ax.set_xlabel("Probabilidad (%)")
            ax.grid(axis="x", alpha=0.2)
            plt.tight_layout(pad=0.5)
            st.pyplot(fig, use_container_width=True)

            # Resumen de entrada
            st.markdown('<span class="section-label">Parámetros utilizados</span>',
                        unsafe_allow_html=True)
            resumen = {
                "Categoría":    categoria,
                "Tipo":         tipo,
                "Rating":       f"{rating:.1f}",
                "Reseñas":      f"{int(reviews):,}",
                "Tamaño":       f"{size_mb:.1f} MB",
                "Precio":       f"${price:.2f}",
                "Modelo":       modelo_elegido,
            }
            st.dataframe(
                pd.DataFrame.from_dict(resumen, orient="index", columns=["Valor"]),
                use_container_width=True
            )

        else:
            st.markdown(f"""
            <div class="card" style="text-align:center; padding:48px 20px;">
                <div style="font-family:'DM Mono',monospace; font-size:11px;
                            color:{C_MUTED}; letter-spacing:.08em;">
                    Configura los atributos y presiona<br>
                    <span style="color:{C_MINT};">EJECUTAR PREDICCIÓN</span>
                </div>
            </div>
            """, unsafe_allow_html=True)