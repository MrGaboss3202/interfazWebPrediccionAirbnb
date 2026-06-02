# -*- coding: utf-8 -*-
"""
Interfaz web - Predicción de precios de Airbnb en la Ciudad de México
=====================================================================
Modelos de regresión incluidos (según indicación del profesor):
    - Regresión lineal múltiple
    - Regresión polinómica grado 1
    - Regresión polinómica grado 2

Construida con Streamlit. Se publica con pyngrok (ver lanzar_en_colab.ipynb).

Ejecutar localmente:
    streamlit run app.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import rcParams
from matplotlib.colors import LinearSegmentedColormap

import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# --------------------------------------------------------------------------- #
#  Configuración general y paleta del proyecto                                 #
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title="Airbnb CDMX · Predicción de precios",
    page_icon="🏠",
    layout="wide",
)

# Paleta institucional: oro (coil + UNAM) y azul (PUCE)
COLOR_PRIMARIO   = "#C2871A"   # oro (coil / UNAM)
COLOR_SECUNDARIO = "#1B8DD1"   # azul (PUCE)
COLOR_TERCIARIO  = "#0E3D8C"   # azul marino (PUCE)
COLOR_CUARTO     = "#1B8DD1"
COLOR_VERDE      = "#1B8DD1"
COLOR_ROJO       = "#0E3D8C"
COLOR_OSCURO     = "#222a3d"
COLOR_GRIS       = "#6b7080"
COLOR_FONDO      = "#FBF9F3"

PALETA_PROYECTO = [COLOR_PRIMARIO, COLOR_SECUNDARIO, COLOR_TERCIARIO,
                   COLOR_CUARTO, "#E0A53A", "#0E3D8C", COLOR_GRIS]
CMAP_PROYECTO = LinearSegmentedColormap.from_list(
    "proyecto_correlacion",
    ["#f4e8ce", "#d6a93e", "#78aacd", "#2878b9", "#0E3D8C"])

rcParams.update({
    "figure.facecolor": "white", "figure.dpi": 110,
    "axes.facecolor": COLOR_FONDO, "axes.edgecolor": COLOR_OSCURO,
    "axes.linewidth": 0.8, "axes.labelcolor": COLOR_OSCURO, "axes.labelsize": 11,
    "axes.labelweight": "medium", "axes.titlesize": 13, "axes.titleweight": "bold",
    "axes.titlecolor": COLOR_OSCURO, "axes.titlepad": 12,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True,
    "axes.prop_cycle": plt.cycler(color=PALETA_PROYECTO),
    "grid.color": "#dcdcdc", "grid.linewidth": 0.6, "grid.alpha": 0.6,
    "xtick.color": COLOR_OSCURO, "ytick.color": COLOR_OSCURO,
    "xtick.labelsize": 10, "ytick.labelsize": 10,
    "font.family": "DejaVu Sans", "font.size": 10.5,
    "legend.frameon": False, "legend.fontsize": 10,
})
sns.set_palette(PALETA_PROYECTO)

# Rutas (configurable con la variable de entorno AIRBNB_DATA_DIR) -----------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("AIRBNB_DATA_DIR", os.path.join(BASE_DIR, "data"))
ASSETS_DIR = os.path.join(BASE_DIR, "assets")
CSV_PATH = os.path.join(DATA_DIR, "cdmx_listings_reducido.csv")
SHP_DIR  = os.path.join(DATA_DIR, "poligonos_alcaldias_cdmx")

# Helper para embeber archivos (fuente OTF / banderas) como data URI
import base64 as _b64

def _data_uri(path: str, mime: str) -> str:
    if not os.path.exists(path):
        return ""
    with open(path, "rb") as f:
        return f"data:{mime};base64,{_b64.b64encode(f.read()).decode()}"

_FONT_COOLVETICA = _data_uri(
    os.path.join(ASSETS_DIR, "fonts", "Coolvetica-Rg.otf"), "font/otf")
_FLAG_MX = _data_uri(os.path.join(ASSETS_DIR, "flag_mexico.png"), "image/png")
_FLAG_EC = _data_uri(os.path.join(ASSETS_DIR, "flag_ecuador.png"), "image/png")

# Estilos globales (paleta institucional + fuente Coolvetica embebida)
st.markdown(f"""
<style>
  @font-face {{ font-family:'Coolvetica';
    src:url('{_FONT_COOLVETICA}') format('opentype');
    font-weight:400; font-style:normal; font-display:swap; }}
  .block-container {{ padding-top: 0.4rem; max-width: 1180px; }}
  h1 {{ font-family:'Coolvetica','Segoe UI',sans-serif; font-weight:400;
        color:{COLOR_TERCIARIO}; letter-spacing:.01em; font-size:2.3rem; line-height:1.04;}}
  h2, h3 {{ color:{COLOR_OSCURO}; }}
  [data-testid="stMetricValue"] {{ color:{COLOR_PRIMARIO};
        font-family:'Coolvetica','Segoe UI',sans-serif; font-weight:400;
        letter-spacing:.01em; }}
  .badge {{ display:inline-block; padding:3px 12px; border-radius:999px;
           background:#f6ecd6; color:#8a5e11; font-size:.72rem;
           border:1px solid #ecdcb8; font-weight:700; letter-spacing:.07em;
           white-space:nowrap; }}
  .stButton>button {{ background:{COLOR_PRIMARIO}; color:#fff; border:0;
           font-weight:700; border-radius:10px; }}
  .stButton>button:hover {{ background:{COLOR_TERCIARIO}; color:#fff; }}

  /* Tira navy con etiqueta y banderas */
  .ins-strip {{
    background:linear-gradient(90deg,{COLOR_TERCIARIO} 0%,#103f8f 55%,#175ea8 100%);
    color:#fff; padding:9px 28px; display:flex; align-items:center;
    justify-content:space-between; gap:18px; margin: -1rem -1rem 14px;
    font-family:'Coolvetica','Segoe UI',sans-serif; letter-spacing:.05em;
  }}
  .ins-strip .lead {{ font-size:.96rem; letter-spacing:.1em; }}
  .ins-strip .sub  {{ opacity:.82; font-size:.78rem; letter-spacing:.04em;
        font-family:"Segoe UI",sans-serif; margin-left:14px; }}
  .ins-strip .flags {{ display:flex; gap:8px; }}
  .ins-strip .flag {{ width:36px; height:24px; object-fit:cover; border-radius:2px;
        box-shadow:0 0 0 1px rgba(255,255,255,.4); }}
  /* Acento dorado debajo de la banda de logos */
  .ins-accent {{ border:0; border-top:3px solid {COLOR_PRIMARIO};
        margin: 6px -1rem 18px; }}
</style>
""", unsafe_allow_html=True)


def encabezado_logos():
    # Tira institucional superior: etiqueta + banderas (México luego Ecuador)
    st.markdown(f"""
    <div class="ins-strip">
      <div><span class="lead">PROYECTO COIL · UNAM × PUCE</span>
        <span class="sub">Aprendizaje automático — predicción de precios de Airbnb en CDMX</span></div>
      <div class="flags">
        <img class="flag" src="{_FLAG_MX}" alt="Bandera de México">
        <img class="flag" src="{_FLAG_EC}" alt="Bandera de Ecuador">
      </div>
    </div>
    """, unsafe_allow_html=True)
    # Banda blanca: coil / barra divisora / UNAM / PUCE
    c1, csep, c2, c3, c4 = st.columns([1.7, 0.15, 0.7, 0.8, 6.65], gap="small")
    coil_unam = os.path.join(ASSETS_DIR, "coil_unam.png")
    unam = os.path.join(ASSETS_DIR, "unam.png")
    puce = os.path.join(ASSETS_DIR, "puce.png")
    if os.path.exists(coil_unam):
        c1.image(coil_unam, width=150)
    csep.markdown(
        "<div style='height:54px; width:1px; background:#dcd6c5; "
        "margin:10px auto 0;'></div>", unsafe_allow_html=True)
    if os.path.exists(unam):
        c2.image(unam, width=60)
    if os.path.exists(puce):
        c3.image(puce, width=64)
    c4.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
    airbnb = os.path.join(ASSETS_DIR, "airbnb.png")
    if os.path.exists(airbnb):
        cc1, cc2 = c4.columns([5, 2])
        cc2.image(airbnb, width=110)
    c4.markdown(
        f"<div style='text-align:right; color:{COLOR_GRIS}; "
        f"font-size:.76rem; letter-spacing:.02em; margin-top:-4px;'>"
        f"Fuente de datos · Inside Airbnb (CDMX)</div>",
        unsafe_allow_html=True)
    st.markdown('<hr class="ins-accent">', unsafe_allow_html=True)

# Variables del modelo (idénticas al notebook del proyecto)
NUMERICAS = ["accommodates", "bathrooms", "bedrooms", "beds", "minimum_nights",
             "number_of_reviews", "review_scores_rating", "availability_365"]
CATEGORICAS_OHE = ["room_type", "alcaldia_calculada", "property_type"]
BOOLEANAS = ["instant_bookable", "host_is_superhost"]
VARIABLES_POLY = ["accommodates", "bedrooms", "beds", "bathrooms"]


# --------------------------------------------------------------------------- #
#  Carga y preparación de datos (igual que el notebook)                        #
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner="Cargando y preparando los datos…")
def preparar_datos():
    df = pd.read_csv(CSV_PATH, low_memory=False)

    # 1) Limpieza de price: quitar "$" y "," y convertir a número
    df["price"] = df["price"].replace(r"[\$,]", "", regex=True).astype(float)
    df = df.dropna(subset=["price"]).copy()

    # 2) Eliminación de outliers de price con el método IQR
    q1, q3 = df["price"].quantile(0.25), df["price"].quantile(0.75)
    iqr = q3 - q1
    df = df[(df["price"] >= q1 - 1.5 * iqr) & (df["price"] <= q3 + 1.5 * iqr)].copy()

    # 3) alcaldia_calculada a partir de latitude/longitude (unión espacial)
    df["alcaldia_calculada"] = asignar_alcaldia(df)

    # 4) Selección de columnas del modelo
    columnas = ["price", "room_type", "alcaldia_calculada", "property_type"] + \
               NUMERICAS + BOOLEANAS
    dfm = df[columnas].copy()

    # 5) Imputación: numéricas -> mediana, categóricas -> moda
    for c in NUMERICAS:
        dfm[c] = dfm[c].fillna(dfm[c].median())
    for c in ["room_type", "alcaldia_calculada", "property_type"]:
        dfm[c] = dfm[c].fillna(dfm[c].mode()[0])

    # 6) Booleanas t/f -> 1/0
    for c in BOOLEANAS:
        if dfm[c].dtype == object:
            dfm[c] = dfm[c].map({"t": 1, "f": 0}).fillna(0).astype(int)

    # 7) Agrupar property_type poco frecuentes (<100) en "Otro"
    frec = dfm["property_type"].value_counts()
    frecuentes = frec[frec >= 100].index
    dfm["property_type"] = np.where(
        dfm["property_type"].isin(frecuentes), dfm["property_type"], "Otro")

    return dfm.reset_index(drop=True)


def asignar_alcaldia(df):
    """Une cada alojamiento con el polígono de su alcaldía (geopandas).
    Si geopandas o el shapefile no están disponibles, usa neighbourhood_cleansed."""
    try:
        import glob
        import geopandas as gpd
        shp = glob.glob(os.path.join(SHP_DIR, "**", "*.shp"), recursive=True)
        if not shp:
            raise FileNotFoundError("shapefile no encontrado")
        alcaldias = gpd.read_file(shp[0]).to_crs("EPSG:4326")
        col = next((c for c in ["NOMGEO", "NOM_MUN", "nomgeo", "alcaldia",
                                 "ALCALDIA", "nombre", "NOMBRE"]
                    if c in alcaldias.columns), None)
        gdf = gpd.GeoDataFrame(
            df.copy(),
            geometry=gpd.points_from_xy(df["longitude"], df["latitude"]),
            crs="EPSG:4326")
        gdf = gpd.sjoin(gdf, alcaldias[[col, "geometry"]],
                        how="left", predicate="within")
        serie = gdf[col]
        # Rellenar puntos fuera de polígonos con la colonia oficial
        if "neighbourhood_cleansed" in df.columns:
            serie = serie.fillna(df["neighbourhood_cleansed"])
        return serie.values
    except Exception as e:  # Respaldo robusto
        st.info("ℹ️ Usando `neighbourhood_cleansed` como alcaldía "
                f"(geopandas/shapefile no disponible: {e}).")
        return df["neighbourhood_cleansed"].values


@st.cache_resource(show_spinner="Entrenando los modelos de regresión…")
def entrenar_modelos():
    dfm = preparar_datos()

    # Codificación One-Hot de variables categóricas nominales
    X = pd.get_dummies(dfm.drop(columns="price"),
                       columns=CATEGORICAS_OHE, drop_first=True, dtype=int)
    y = dfm["price"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)

    resultado = {"dfm": dfm, "X": X, "columnas": list(X.columns),
                 "y_train": y_train, "y_test": y_test, "modelos": {}}

    # ---- Modelo 1: Regresión lineal múltiple ----
    lin = LinearRegression().fit(X_train, y_train)
    resultado["modelos"]["Regresión lineal múltiple"] = {
        "modelo": lin, "tipo": "lineal",
        "pred_train": lin.predict(X_train), "pred_test": lin.predict(X_test)}

    # ---- Modelos polinómicos grado 1 y 2 ----
    for grado in (1, 2):
        poly = PolynomialFeatures(degree=grado, include_bias=False)
        tr_num = poly.fit_transform(X_train[VARIABLES_POLY])
        te_num = poly.transform(X_test[VARIABLES_POLY])
        nombres = poly.get_feature_names_out(VARIABLES_POLY)
        tr_num = pd.DataFrame(tr_num, columns=nombres, index=X_train.index)
        te_num = pd.DataFrame(te_num, columns=nombres, index=X_test.index)
        Xtr = pd.concat([X_train.drop(columns=VARIABLES_POLY), tr_num], axis=1)
        Xte = pd.concat([X_test.drop(columns=VARIABLES_POLY), te_num], axis=1)
        modelo = LinearRegression().fit(Xtr, y_train)
        resultado["modelos"][f"Regresión polinómica grado {grado}"] = {
            "modelo": modelo, "tipo": "poly", "grado": grado, "poly": poly,
            "columnas": list(Xtr.columns),
            "pred_train": modelo.predict(Xtr), "pred_test": modelo.predict(Xte)}

    return resultado


def evaluar(y_train, p_train, y_test, p_test):
    return {
        "RMSE entrenamiento": np.sqrt(mean_squared_error(y_train, p_train)),
        "RMSE prueba":        np.sqrt(mean_squared_error(y_test, p_test)),
        "MAE entrenamiento":  mean_absolute_error(y_train, p_train),
        "MAE prueba":         mean_absolute_error(y_test, p_test),
        "R² entrenamiento":   r2_score(y_train, p_train),
        "R² prueba":          r2_score(y_test, p_test)}


def construir_fila(entradas, columnas):
    """Construye una fila alineada con las columnas de entrenamiento (lineal)."""
    fila = pd.DataFrame([{c: 0 for c in columnas}])
    for c in NUMERICAS + BOOLEANAS:
        if c in fila.columns:
            fila[c] = entradas[c]
    for var in CATEGORICAS_OHE:
        col = f"{var}_{entradas[var]}"
        if col in fila.columns:
            fila[col] = 1
    return fila[columnas]


# --------------------------------------------------------------------------- #
#  Barra lateral                                                               #
# --------------------------------------------------------------------------- #
st.sidebar.markdown(
    f'<div class="marca"><span class="punto"></span>'
    f'<strong style="font-size:1.05rem;color:{COLOR_OSCURO}">Airbnb CDMX</strong></div>',
    unsafe_allow_html=True)
st.sidebar.caption("Predicción de precios · Modelos de regresión")
seccion = st.sidebar.radio(
    "Navegación",
    ["Inicio", "Análisis exploratorio", "Modelos de regresión", "Predicción"],
    label_visibility="collapsed")
st.sidebar.divider()
st.sidebar.caption("Proyecto académico · Aprendizaje automático\n\n"
                   "Datos: listings de Airbnb (CDMX)")

datos = entrenar_modelos()
dfm = datos["dfm"]

# Barra institucional con los logos (coil · UNAM · PUCE) en la parte superior
encabezado_logos()


# --------------------------------------------------------------------------- #
#  SECCIÓN: Inicio                                                             #
# --------------------------------------------------------------------------- #
if seccion == "Inicio":
    st.markdown('<span class="badge">PROYECTO · APRENDIZAJE AUTOMÁTICO</span>',
                unsafe_allow_html=True)
    st.title("Predicción de precios de Airbnb en la Ciudad de México")
    st.markdown(
        "Interfaz web del proyecto de regresión. A partir de las características "
        "de un alojamiento se estima su **precio por noche** usando tres modelos: "
        "**regresión lineal múltiple** y **regresión polinómica de grados 1 y 2**.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Alojamientos", f"{len(dfm):,}")
    c2.metric("Precio promedio", f"${dfm['price'].mean():,.0f}")
    c3.metric("Precio mediano", f"${dfm['price'].median():,.0f}")
    c4.metric("Alcaldías", f"{dfm['alcaldia_calculada'].nunique()}")

    st.divider()
    cc1, cc2 = st.columns([3, 2])
    with cc1:
        st.subheader("¿Qué incluye la interfaz?")
        st.markdown(
            "- **Análisis exploratorio** — distribución de precios, correlaciones, "
            "dispersión y comparación por categorías.\n"
            "- **Modelos de regresión** — métricas (RMSE, MAE, R²) y gráficas de "
            "valores reales vs. predichos y de residuos.\n"
            "- **Predicción** — formulario interactivo para estimar el precio de un "
            "alojamiento con cualquiera de los tres modelos.")
    with cc2:
        st.subheader("Variable objetivo")
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(dfm["price"], bins=50, color=COLOR_PRIMARIO,
                edgecolor="white", linewidth=0.5)
        ax.set_xlabel("Precio por noche"); ax.set_ylabel("Alojamientos")
        ax.set_title("Distribución de precios")
        st.pyplot(fig, use_container_width=True)


# --------------------------------------------------------------------------- #
#  SECCIÓN: Análisis exploratorio                                             #
# --------------------------------------------------------------------------- #
elif seccion == "Análisis exploratorio":
    st.title("Análisis exploratorio")
    st.caption("Relación entre las variables seleccionadas y el precio.")

    t1, t2, t3, t4 = st.tabs(
        ["Distribución de precios", "Correlaciones",
         "Dispersión", "Por categoría"])

    with t1:
        fig, ax = plt.subplots(figsize=(8.5, 4.6))
        ax.hist(dfm["price"], bins=50, color=COLOR_PRIMARIO,
                edgecolor="white", linewidth=0.5)
        ax.set_xlabel("Precio por noche"); ax.set_ylabel("Cantidad de alojamientos")
        ax.set_title("Distribución de precios después de eliminar outliers")
        st.pyplot(fig, use_container_width=True)
        st.caption(f"Tras eliminar outliers con IQR quedan {len(dfm):,} registros. "
                   f"Precio promedio ≈ ${dfm['price'].mean():,.0f}, "
                   f"mediana ${dfm['price'].median():,.0f}.")

    with t2:
        corr = dfm[["price"] + NUMERICAS].corr()
        fig, ax = plt.subplots(figsize=(9, 6.2))
        sns.heatmap(corr.abs(), annot=corr, fmt=".2f", cmap=CMAP_PROYECTO,
                    vmin=0, vmax=1, linewidths=0.5, linecolor="white",
                    cbar_kws={"label": "|correlación|"}, ax=ax)
        ax.set_title("Matriz de correlación entre variables numéricas")
        st.pyplot(fig, use_container_width=True)

    with t3:
        var = st.selectbox("Variable numérica", NUMERICAS, index=0)
        fig, ax = plt.subplots(figsize=(8.5, 4.6))
        ax.scatter(dfm[var], dfm["price"], alpha=0.35, color=COLOR_SECUNDARIO,
                   edgecolors="white", linewidth=0.3, s=28)
        ax.set_xlabel(var); ax.set_ylabel("price")
        ax.set_title(f"Relación entre {var} y price")
        st.pyplot(fig, use_container_width=True)

    with t4:
        cat = st.radio("Variable categórica", ["room_type", "alcaldia_calculada"],
                       horizontal=True)
        orden = (dfm.groupby(cat)["price"].median()
                 .sort_values(ascending=False).index)
        ancho = 13 if cat == "alcaldia_calculada" else 8.5
        fig, ax = plt.subplots(figsize=(ancho, 5))
        sns.boxplot(data=dfm, x=cat, y="price", order=orden,
                    color=COLOR_SECUNDARIO, fliersize=2, linewidth=1, ax=ax)
        ax.set_xlabel(cat); ax.set_ylabel("Precio")
        ax.set_title(f"Distribución de precios por {cat}")
        ax.tick_params(axis="x", rotation=30)
        st.pyplot(fig, use_container_width=True)


# --------------------------------------------------------------------------- #
#  SECCIÓN: Modelos de regresión                                              #
# --------------------------------------------------------------------------- #
elif seccion == "Modelos de regresión":
    st.title("Modelos de regresión")
    st.caption("Regresión lineal múltiple y polinómica de grados 1 y 2.")

    filas = []
    for nombre, m in datos["modelos"].items():
        met = evaluar(datos["y_train"], m["pred_train"],
                      datos["y_test"], m["pred_test"])
        filas.append({"Modelo": nombre, **met})
    tabla = pd.DataFrame(filas).set_index("Modelo")

    st.subheader("Comparación de métricas")
    st.dataframe(
        tabla.style.format({
            "RMSE entrenamiento": "{:,.1f}", "RMSE prueba": "{:,.1f}",
            "MAE entrenamiento": "{:,.1f}", "MAE prueba": "{:,.1f}",
            "R² entrenamiento": "{:.3f}", "R² prueba": "{:.3f}"})
        .background_gradient(subset=["R² prueba"], cmap=CMAP_PROYECTO),
        use_container_width=True)

    mejor = tabla["R² prueba"].idxmax()
    st.success(f"Mejor desempeño en prueba: **{mejor}** "
               f"(R² = {tabla.loc[mejor, 'R² prueba']:.3f}, "
               f"RMSE = ${tabla.loc[mejor, 'RMSE prueba']:,.0f}).")

    st.divider()
    sel = st.selectbox("Ver gráficas del modelo", list(datos["modelos"].keys()))
    m = datos["modelos"][sel]
    y_test = datos["y_test"]; pred = m["pred_test"]
    residuos = y_test.values - pred

    g1, g2 = st.columns(2)
    with g1:
        fig, ax = plt.subplots(figsize=(6.2, 5.2))
        ax.scatter(y_test, pred, alpha=0.35, color=COLOR_SECUNDARIO,
                   edgecolors="white", linewidth=0.3, s=26)
        lim = [min(y_test.min(), pred.min()), max(y_test.max(), pred.max())]
        ax.plot(lim, lim, "--", color=COLOR_PRIMARIO, linewidth=1.6)
        ax.set_xlabel("Precio real"); ax.set_ylabel("Precio predicho")
        ax.set_title("Valores reales vs. valores predichos")
        st.pyplot(fig, use_container_width=True)
    with g2:
        fig, ax = plt.subplots(figsize=(6.2, 5.2))
        ax.scatter(pred, residuos, alpha=0.35, color=COLOR_TERCIARIO,
                   edgecolors="white", linewidth=0.3, s=26)
        ax.axhline(0, linestyle="--", color=COLOR_PRIMARIO, linewidth=1.6)
        ax.set_xlabel("Precio predicho"); ax.set_ylabel("Residuo")
        ax.set_title("Residuos del modelo")
        st.pyplot(fig, use_container_width=True)

    fig, ax = plt.subplots(figsize=(8.5, 4))
    ax.hist(residuos, bins=50, color=COLOR_PRIMARIO, edgecolor="white", linewidth=0.5)
    ax.axvline(0, linestyle="--", color=COLOR_OSCURO, linewidth=1)
    ax.set_xlabel("Residuo"); ax.set_ylabel("Frecuencia")
    ax.set_title("Distribución de residuos")
    st.pyplot(fig, use_container_width=True)


# --------------------------------------------------------------------------- #
#  SECCIÓN: Predicción                                                         #
# --------------------------------------------------------------------------- #
elif seccion == "Predicción":
    st.title("Predicción de precio")
    st.caption("Ingresa las características del alojamiento y estima su precio "
               "por noche con cada modelo.")

    columnas = datos["columnas"]
    col_a, col_b = st.columns(2)
    entradas = {}
    with col_a:
        entradas["room_type"] = st.selectbox(
            "Tipo de habitación", sorted(dfm["room_type"].unique()))
        entradas["alcaldia_calculada"] = st.selectbox(
            "Alcaldía", sorted(dfm["alcaldia_calculada"].unique()))
        entradas["property_type"] = st.selectbox(
            "Tipo de propiedad", sorted(dfm["property_type"].unique()))
        entradas["accommodates"] = st.slider("Capacidad (huéspedes)", 1, 16, 2)
        entradas["bedrooms"] = st.slider("Recámaras", 0, 10, 1)
    with col_b:
        entradas["beds"] = st.slider("Camas", 0, 16, 1)
        entradas["bathrooms"] = st.slider("Baños", 0.0, 8.0, 1.0, step=0.5)
        entradas["minimum_nights"] = st.slider("Noches mínimas", 1, 60, 2)
        entradas["number_of_reviews"] = st.slider("Número de reseñas", 0, 800, 20)
        entradas["review_scores_rating"] = st.slider(
            "Calificación (0–5)", 0.0, 5.0, 4.7, step=0.1)
    cc1, cc2 = st.columns(2)
    entradas["availability_365"] = cc1.slider("Disponibilidad (días/año)", 0, 365, 180)
    entradas["instant_bookable"] = 1 if cc2.checkbox("Reserva instantánea") else 0
    entradas["host_is_superhost"] = 1 if cc2.checkbox("Anfitrión Superhost") else 0

    if st.button("Estimar precio", type="primary", use_container_width=True):
        fila_lineal = construir_fila(entradas, columnas)
        st.subheader("Precio estimado por noche")
        cols = st.columns(3)
        for (nombre, m), c in zip(datos["modelos"].items(), cols):
            if m["tipo"] == "lineal":
                pred = m["modelo"].predict(fila_lineal)[0]
            else:
                num = pd.DataFrame(
                    m["poly"].transform(fila_lineal[VARIABLES_POLY]),
                    columns=m["poly"].get_feature_names_out(VARIABLES_POLY))
                base = fila_lineal.drop(columns=VARIABLES_POLY).reset_index(drop=True)
                fila = pd.concat([base, num], axis=1)[m["columnas"]]
                pred = m["modelo"].predict(fila)[0]
            c.metric(nombre, f"${max(pred, 0):,.0f}")
        st.caption("Estimación de referencia; el precio real depende de muchos "
                   "factores adicionales no incluidos en el modelo.")
