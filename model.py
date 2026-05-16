"""
============================================================
  model.py — Pipeline de Datos y Machine Learning
  Proyecto IA 2do Corte — Google Play Store
  Autores: Carlos Saul Villabona Pinilla
           Edwar Alejandro Jimenez Rios
  UNAB — Ingeniería de Sistemas

  Este módulo es independiente de Streamlit.
  Contiene toda la lógica de:
    - Preprocesamiento y limpieza de datos
    - Feature Engineering
    - Reducción de dimensionalidad (PCA)
    - Entrenamiento y evaluación de modelos ML
    - Predicción sobre nuevas observaciones

  Uso desde app.py:
      from model import cargar_y_preprocesar, entrenar_modelos, predecir
============================================================
"""

import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

# --- Preprocesamiento ---
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer

# --- Reducción de dimensionalidad ---
from sklearn.decomposition import PCA

# --- Modelos de Machine Learning ---
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier

# --- Evaluación ---
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score
)

# ─── Semilla global ───────────────────────────────────────────────────────────
SEED = 42
np.random.seed(SEED)

# ─── Umbral de popularidad ────────────────────────────────────────────────────
INSTALLS_UMBRAL = 100_000

# ─── Varianza mínima para PCA ─────────────────────────────────────────────────
PCA_VARIANZA = 0.90


# ============================================================
#  FUNCIÓN 1 — PREPROCESAMIENTO Y LIMPIEZA
# ============================================================

def cargar_y_preprocesar(ruta_csv: str = "googleplaystore.csv") -> pd.DataFrame:
    """
    Carga el dataset de Google Play Store y aplica el pipeline
    completo de limpieza y preprocesamiento.

    Pasos:
        1. Eliminar filas duplicadas
        2. Corregir categoría inválida ('1.9')
        3. Limpiar y convertir Installs (texto → entero)
        4. Limpiar y convertir Price (texto con $ → float)
        5. Convertir Size a MB (MB/KB → float)
        6. Convertir Reviews a numérico
        7. Filtrar outliers en Rating (valores > 5)
        8. Imputar nulos en Rating (mediana por categoría)
        9. Imputar nulos restantes (Type, Content Rating, Size_MB)
       10. Crear features derivadas: Reviews_log, Installs_log, Popular

    Args:
        ruta_csv: Ruta al archivo googleplaystore.csv

    Returns:
        DataFrame limpio con features derivadas incluidas.
    """

    df = pd.read_csv(ruta_csv)

    # ── 1. Eliminar duplicados ────────────────────────────────────────────────
    df.drop_duplicates(inplace=True)

    # ── 2. Corregir categoría inválida ────────────────────────────────────────
    # El valor '1.9' no es una categoría válida; corresponde a un error de entrada.
    df = df[df['Category'] != '1.9']

    # ── 3. Limpiar Installs ───────────────────────────────────────────────────
    # Formato original: '10,000+', '1,000,000+', 'Free'
    df['Installs'] = (
        df['Installs']
        .str.replace(',', '', regex=False)
        .str.replace('+', '', regex=False)
        .replace('Free', '0')
    )
    df['Installs'] = pd.to_numeric(df['Installs'], errors='coerce')

    # ── 4. Limpiar Price ──────────────────────────────────────────────────────
    # Formato original: '$4.99', '0'
    df['Price'] = df['Price'].str.replace('$', '', regex=False)
    df['Price'] = pd.to_numeric(df['Price'], errors='coerce').fillna(0)

    # ── 5. Convertir Size a MB ────────────────────────────────────────────────
    def _convertir_size(s):
        if pd.isnull(s) or s == 'Varies with device':
            return np.nan
        s = str(s).strip()
        if s.endswith('M'):
            return float(s[:-1])
        elif s.endswith('k'):
            return float(s[:-1]) / 1024
        return np.nan

    df['Size_MB'] = df['Size'].apply(_convertir_size)

    # ── 6. Convertir Reviews a numérico ───────────────────────────────────────
    df['Reviews'] = pd.to_numeric(df['Reviews'], errors='coerce')

    # ── 7. Filtrar outliers en Rating ─────────────────────────────────────────
    # Valor máximo detectado: 19 (imposible en escala 1–5). Se conservan nulos.
    df = df[df['Rating'].between(1.0, 5.0) | df['Rating'].isnull()]

    # ── 8. Imputar nulos en Rating (mediana por categoría) ────────────────────
    # Se usa mediana porque la distribución del Rating está ligeramente sesgada.
    df['Rating'] = df.groupby('Category')['Rating'].transform(
        lambda x: x.fillna(x.median())
    )
    df['Rating'].fillna(df['Rating'].median(), inplace=True)

    # ── 9. Imputar nulos restantes ────────────────────────────────────────────
    df['Type'].fillna(df['Type'].mode()[0], inplace=True)
    df['Content Rating'].fillna(df['Content Rating'].mode()[0], inplace=True)
    df['Size_MB'].fillna(df['Size_MB'].median(), inplace=True)
    df['Reviews'].fillna(df['Reviews'].median(), inplace=True)

    # ── 10. Features derivadas ────────────────────────────────────────────────
    # Transformación logarítmica para reducir sesgo extremo
    df['Reviews_log']  = np.log1p(df['Reviews'])
    df['Installs_log'] = np.log1p(df['Installs'])

    # Variable target binaria
    df['Popular'] = (df['Installs'] > INSTALLS_UMBRAL).astype(int)

    return df


# ============================================================
#  FUNCIÓN 2 — FEATURE ENGINEERING Y ENTRENAMIENTO
# ============================================================

def entrenar_modelos(df: pd.DataFrame) -> dict:
    """
    Aplica Feature Engineering completo y entrena 5 modelos de
    clasificación supervisada sobre el dataset preprocesado.

    Pipeline:
        1. Label Encoding para Type y Content Rating
        2. One-Hot Encoding para Category (drop_first=True)
        3. Selección de features relevantes
        4. Normalización con StandardScaler
        5. PCA con umbral del 90% de varianza explicada
        6. Split 80% Train / 20% Test (stratificado)
        7. Entrenamiento y evaluación de 5 modelos

    Args:
        df: DataFrame limpio retornado por cargar_y_preprocesar()

    Returns:
        Diccionario con modelos entrenados, métricas, artefactos
        de transformación y datos de test listos para evaluación.
    """

    df = df.copy()

    # ── 1. Label Encoding ─────────────────────────────────────────────────────
    le_type = LabelEncoder()
    le_cr   = LabelEncoder()

    df['Type_enc']          = le_type.fit_transform(df['Type'])
    df['ContentRating_enc'] = le_cr.fit_transform(df['Content Rating'])

    # ── 2. One-Hot Encoding para Category ─────────────────────────────────────
    df_enc = pd.get_dummies(df, columns=['Category'], drop_first=True, dtype=int)

    # ── 3. Selección de features ──────────────────────────────────────────────
    cat_dummies  = [c for c in df_enc.columns if c.startswith('Category_')]
    num_features = [
        'Rating', 'Reviews_log', 'Size_MB',
        'Price', 'Type_enc', 'ContentRating_enc'
    ]
    feature_cols = num_features + cat_dummies

    X = df_enc[feature_cols].copy()
    y = df_enc['Popular'].copy()

    # ── 4. Normalización ──────────────────────────────────────────────────────
    # ── Imputar NaN residuales antes de escalar ───────────────────────────────
    imputer  = SimpleImputer(strategy="median")
    X        = pd.DataFrame(imputer.fit_transform(X), columns=feature_cols)

    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # ── 5. PCA ────────────────────────────────────────────────────────────────
    # Se ajusta PCA completo para calcular varianza acumulada
    pca_full = PCA(random_state=SEED)
    pca_full.fit(X_scaled)
    varianza_acum = np.cumsum(pca_full.explained_variance_ratio_)
    n_comp = int(np.argmax(varianza_acum >= PCA_VARIANZA) + 1)

    # PCA reducido con n_comp componentes
    pca   = PCA(n_components=n_comp, random_state=SEED)
    X_pca = pca.fit_transform(X_scaled)

    # ── 6. Split Train / Test ─────────────────────────────────────────────────
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_scaled, y,
        test_size=0.20,
        random_state=SEED,
        stratify=y
    )

    # ── 7. Definición y entrenamiento de modelos ───────────────────────────────
    _modelos = {
        'Logistic Regression' : LogisticRegression(max_iter=1000, random_state=SEED),
        'KNN'                 : KNeighborsClassifier(n_neighbors=7),
        'Decision Tree'       : DecisionTreeClassifier(max_depth=10, random_state=SEED),
        'Random Forest'       : RandomForestClassifier(n_estimators=100, max_depth=15, random_state=SEED),
        'Gradient Boosting'   : GradientBoostingClassifier(n_estimators=100, random_state=SEED),
    }

    resultados  = []
    modelos_fit = {}

    for nombre, modelo in _modelos.items():
        modelo.fit(X_tr, y_tr)
        modelos_fit[nombre] = modelo

        y_pred = modelo.predict(X_te)
        y_prob = modelo.predict_proba(X_te)[:, 1]

        resultados.append({
            'Modelo'    : nombre,
            'Accuracy'  : round(accuracy_score(y_te, y_pred), 4),
            'Precision' : round(precision_score(y_te, y_pred, average='weighted', zero_division=0), 4),
            'Recall'    : round(recall_score(y_te, y_pred, average='weighted', zero_division=0), 4),
            'F1-Score'  : round(f1_score(y_te, y_pred, average='weighted', zero_division=0), 4),
            'AUC-ROC'   : round(roc_auc_score(y_te, y_prob), 4),
        })

    return {
        # Modelos entrenados
        'modelos'       : modelos_fit,
        'resultados'    : pd.DataFrame(resultados),

        # Datos de evaluación
        'X_test'        : X_te,
        'y_test'        : y_te,

        # Artefactos de transformación (necesarios para predecir nuevos datos)
        'scaler'        : scaler,
        'imputer'       : imputer,
        'le_type'       : le_type,
        'le_cr'         : le_cr,
        'pca'           : pca,
        'pca_full'      : pca_full,

        # Metadatos de features
        'feature_cols'  : feature_cols,
        'num_features'  : num_features,
        'cat_dummies'   : cat_dummies,

        # PCA info
        'n_comp'        : n_comp,
        'varianza_acum' : varianza_acum,

        # Dataset completo transformado (para visualizaciones)
        'df_enc'        : df_enc,
        'X_scaled'      : X_scaled,
        'y'             : y,
    }


# ============================================================
#  FUNCIÓN 3 — PREDICCIÓN SOBRE NUEVAS OBSERVACIONES
# ============================================================

def predecir(
    artefactos: dict,
    nombre_modelo: str,
    categoria: str,
    tipo: str,
    rating: float,
    reviews: int,
    size_mb: float,
    price: float,
    content_rating: str,
) -> dict:
    """
    Predice si una nueva app será popular usando el modelo entrenado.

    Args:
        artefactos    : Diccionario retornado por entrenar_modelos()
        nombre_modelo : Nombre del modelo a usar (debe existir en artefactos['modelos'])
        categoria     : Categoría de la app (e.g. 'GAME', 'TOOLS')
        tipo          : 'Free' o 'Paid'
        rating        : Calificación promedio (1.0 – 5.0)
        reviews       : Número de reseñas
        size_mb       : Tamaño en MB
        price         : Precio en USD
        content_rating: Clasificación de contenido (e.g. 'Everyone', 'Teen')

    Returns:
        Diccionario con:
            - prediccion  (int): 0 = No Popular, 1 = Popular
            - prob_popular (float): Probabilidad de ser popular [0–1]
            - prob_no_popular (float): Probabilidad de no ser popular [0–1]
    """

    scaler       = artefactos['scaler']
    le_type      = artefactos['le_type']
    le_cr        = artefactos['le_cr']
    feature_cols = artefactos['feature_cols']
    modelo       = artefactos['modelos'][nombre_modelo]

    # ── Construir fila con todas las features en cero ─────────────────────────
    fila = {feat: 0 for feat in feature_cols}

    # Numéricas
    fila['Rating']           = rating
    fila['Reviews_log']      = np.log1p(reviews)
    fila['Size_MB']          = size_mb
    fila['Price']            = price

    # Encoding de tipo
    fila['Type_enc'] = (
        int(le_type.transform([tipo])[0])
        if tipo in le_type.classes_
        else 0
    )

    # Encoding de content rating
    fila['ContentRating_enc'] = (
        int(le_cr.transform([content_rating])[0])
        if content_rating in le_cr.classes_
        else 0
    )

    # One-hot de categoría
    cat_col = f'Category_{categoria}'
    if cat_col in fila:
        fila[cat_col] = 1

    # ── Escalar y predecir ────────────────────────────────────────────────────
    X_input = pd.DataFrame([fila])[feature_cols]
    X_scaled = scaler.transform(X_input)

    prediccion   = int(modelo.predict(X_scaled)[0])
    probabilidad = modelo.predict_proba(X_scaled)[0]

    return {
        'prediccion'      : prediccion,
        'prob_popular'    : float(probabilidad[1]),
        'prob_no_popular' : float(probabilidad[0]),
    }


# ============================================================
#  EJECUCIÓN DIRECTA (prueba del pipeline completo)
# ============================================================

if __name__ == "__main__":
    print("=" * 55)
    print("  PROBANDO PIPELINE COMPLETO — model.py")
    print("=" * 55)

    print("\n[1/3] Cargando y preprocesando datos...")
    df = cargar_y_preprocesar()
    print(f"      ✅ Dataset limpio: {df.shape[0]:,} filas × {df.shape[1]} columnas")
    print(f"      Apps populares: {df['Popular'].sum():,} ({df['Popular'].mean()*100:.1f}%)")

    print("\n[2/3] Entrenando modelos...")
    artefactos = entrenar_modelos(df)
    print(f"      ✅ {len(artefactos['modelos'])} modelos entrenados")
    print(f"      PCA: {artefactos['n_comp']} componentes (90% varianza)")
    print()
    print(artefactos['resultados'].to_string(index=False))

    print("\n[3/3] Predicción de ejemplo...")
    resultado = predecir(
        artefactos    = artefactos,
        nombre_modelo = 'Random Forest',
        categoria     = 'GAME',
        tipo          = 'Free',
        rating        = 4.5,
        reviews       = 50_000,
        size_mb       = 35.0,
        price         = 0.0,
        content_rating= 'Everyone',
    )
    etiqueta = "⭐ POPULAR" if resultado['prediccion'] == 1 else "❌ NO POPULAR"
    print(f"      App: GAME · Free · Rating 4.5 · 50,000 reseñas")
    print(f"      Resultado: {etiqueta}")
    print(f"      Prob. Popular: {resultado['prob_popular']*100:.1f}%")
    print("=" * 55)