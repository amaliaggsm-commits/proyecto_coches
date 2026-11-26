"""
Tasador de coches de segunda mano.

Arrancar:  uv run uvicorn api:app --reload
Web:       http://127.0.0.1:8000
API:       http://127.0.0.1:8000/docs
"""

import json
import sqlite3
import urllib.request
from datetime import date, datetime
from enum import Enum

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

# =============================================================================
# 1. CREAR LA APLICACIÓN
# =============================================================================
app = FastAPI(
    title="Tasador de coches - API",
    description=(
        "API para consultar 96.918 anuncios de coches de segunda mano del Reino Unido "
        "y estimar su precio con un modelo Random Forest.\n\n"
        "La web que usa esta API está en http://127.0.0.1:8000"
    ),
    version="2.0",
    openapi_tags=[
        {"name": "Información", "description": "Marcas, modelos, resumen y catálogo de los datos."},
        {"name": "Consultas", "description": "Búsqueda de coches y precios medios."},
        {"name": "Predicción", "description": "Precio estimado por el modelo de IA."},
        {"name": "Monedas", "description": "Tipos de cambio de una API externa (Frankfurter, Banco Central Europeo)."},
        {"name": "Tasaciones guardadas", "description": "Crear, ver, modificar y borrar tasaciones (CRUD con SQLite)."},
    ],
)

# La carpeta "web" tiene los HTML, el CSS y el JavaScript de la página
app.mount("/web", StaticFiles(directory="web"), name="web")


# =============================================================================
# 2. DATOS Y MODELO
# =============================================================================
coches = pd.read_csv("data/coches.csv")
modelo = joblib.load("modelo.pkl")

# Nombres bonitos de las marcas (en el dataset vienen abreviadas)
NOMBRES_MARCAS = {
    "audi": "Audi", "bmw": "BMW", "ford": "Ford", "hyundi": "Hyundai",
    "merc": "Mercedes-Benz", "skoda": "Skoda", "toyota": "Toyota",
    "vauxhall": "Vauxhall", "vw": "Volkswagen",
}


# Opciones fijas: en /docs salen como desplegables
class Marca(str, Enum):
    audi = "audi"
    bmw = "bmw"
    ford = "ford"
    hyundai = "hyundi"
    mercedes = "merc"
    skoda = "skoda"
    toyota = "toyota"
    vauxhall = "vauxhall"
    volkswagen = "vw"


class Transmision(str, Enum):
    manual = "Manual"
    semiautomatico = "Semi-Auto"
    automatico = "Automatic"


class Combustible(str, Enum):
    gasolina = "Petrol"
    diesel = "Diesel"
    hibrido = "Hybrid"


# =============================================================================
# 3. CONVERSIONES DE UNIDADES
# El dataset es británico: consumo en mpg y distancia en millas.
# Para el usuario usamos km/L y kilómetros.
# =============================================================================
MPG_A_KML = 0.354      # 1 milla por galón británico = 0,354 km por litro
MILLA_A_KM = 1.609     # 1 milla = 1,609 km


def mpg_a_kml(mpg):
    return round(mpg * MPG_A_KML, 1)


def kml_a_mpg(kml):
    return kml / MPG_A_KML


# =============================================================================
# 4. PÁGINAS WEB (no salen en /docs)
# =============================================================================
@app.get("/", include_in_schema=False)
def pagina_inicio():
    return FileResponse("web/inicio.html")


@app.get("/tasar", include_in_schema=False)
def pagina_tasador():
    return FileResponse("web/tasador.html")


@app.get("/mercado", include_in_schema=False)
def pagina_mercado():
    return FileResponse("web/mercado.html")


@app.get("/mis-tasaciones", include_in_schema=False)
def pagina_mis_tasaciones():
    return FileResponse("web/mis-tasaciones.html")


@app.get("/proyecto", include_in_schema=False)
def pagina_proyecto():
    return FileResponse("web/proyecto.html")


# =============================================================================
# 5. API: INFORMACIÓN
# =============================================================================
@app.get("/api/resumen", tags=["Información"], summary="Resumen de los datos")
def resumen():
    return {
        "total_coches": len(coches),
        "total_marcas": coches["brand"].nunique(),
        "total_modelos": coches["model"].nunique(),
        "anio_min": int(coches["year"].min()),
        "anio_max": int(coches["year"].max()),
        "precio_medio_gbp": round(coches["price"].mean()),
        "precio_mediano_gbp": round(coches["price"].median()),
    }


# Descripción de cada columna del dataset (fase de comprensión de los datos)
DESCRIPCIONES = {
    "model": "Modelo del coche",
    "year": "Año de matriculación",
    "price": "Precio de venta en libras (variable a predecir)",
    "transmission": "Tipo de cambio",
    "mileage": "Millas recorridas",
    "fuelType": "Tipo de combustible",
    "tax": "Impuesto de circulación anual en libras",
    "mpg": "Consumo en millas por galón británico",
    "engineSize": "Cilindrada del motor en litros",
    "brand": "Marca (la añadimos al unir los 9 archivos)",
}


COLUMNAS_CATEGORICAS = ["model", "transmission", "fuelType", "brand"]


@app.get("/api/catalogo", tags=["Información"], summary="Catálogo de datos: qué tiene cada columna")
def catalogo():
    resultado = []
    for columna, descripcion in DESCRIPCIONES.items():
        serie = coches[columna]
        fila = {"columna": columna, "descripcion": descripcion, "vacios": int(serie.isnull().sum())}
        if columna in COLUMNAS_CATEGORICAS:
            fila["tipo"] = "Categórica"
            fila["distintos"] = int(serie.nunique())
            fila["ejemplos"] = serie.value_counts().index[:3].tolist()
        else:
            fila["tipo"] = "Numérica"
            fila["minimo"] = float(serie.min())
            fila["maximo"] = float(serie.max())
            fila["media"] = round(float(serie.mean()), 1)
        resultado.append(fila)
    return resultado


@app.get("/api/marcas", tags=["Información"], summary="Marcas con su número de coches")
def marcas():
    conteo = coches["brand"].value_counts()
    return [
        {"id": marca, "nombre": NOMBRES_MARCAS[marca], "coches": int(total)}
        for marca, total in conteo.items()
    ]


@app.get("/api/modelos/{marca}", tags=["Información"], summary="Modelos de una marca")
def modelos(marca: Marca):
    lista = sorted(coches[coches["brand"] == marca.value]["model"].unique().tolist())
    return {"marca": marca.value, "modelos": lista}


@app.get("/api/ficha/{marca}/{modelo_coche}", tags=["Información"],
         summary="Valores típicos de un modelo")
def ficha_modelo(marca: Marca, modelo_coche: str):
    """Valores más habituales de un modelo. La web los usa para rellenar el formulario."""
    filtro = coches[(coches["brand"] == marca.value) & (coches["model"] == modelo_coche)]
    if filtro.empty:
        raise HTTPException(404, f"No hay datos del modelo {modelo_coche}")
    return {
        "anuncios": len(filtro),
        "anio_tipico": int(filtro["year"].median()),
        "motor_tipico": float(filtro["engineSize"].mode()[0]),
        "consumo_kml_tipico": mpg_a_kml(filtro["mpg"].median()),
        "impuesto_tipico_gbp": int(filtro["tax"].median()),
        "transmision_mas_comun": filtro["transmission"].mode()[0],
        "combustible_mas_comun": filtro["fuelType"].mode()[0],
        "precio_medio_gbp": round(filtro["price"].mean()),
    }


# =============================================================================
# 6. API: CONSULTAS
# =============================================================================
@app.get("/api/coches/{marca}", tags=["Consultas"], summary="Buscar coches de una marca")
def buscar_coches(
    marca: Marca,
    modelo_coche: str | None = Query(None, description="Opcional, por ejemplo A3"),
    anio: int | None = Query(None, ge=2000, le=2020, description="Año, de 2000 a 2020"),
    precio_max: int | None = Query(None, ge=0, description="Precio máximo en libras"),
    limite: int = Query(20, ge=1, le=100),
):
    filtro = coches[coches["brand"] == marca.value]
    if modelo_coche:
        filtro = filtro[filtro["model"] == modelo_coche]
    if anio:
        filtro = filtro[filtro["year"] == anio]
    if precio_max:
        filtro = filtro[filtro["price"] <= precio_max]

    resultado = []
    for _, fila in filtro.head(limite).iterrows():
        resultado.append({
            "modelo": fila["model"],
            "anio": int(fila["year"]),
            "precio_gbp": int(fila["price"]),
            "km": round(fila["mileage"] * MILLA_A_KM),
            "transmision": fila["transmission"],
            "combustible": fila["fuelType"],
            "motor": float(fila["engineSize"]),
            "consumo_kml": mpg_a_kml(fila["mpg"]),
        })
    return {"encontrados": len(filtro), "coches": resultado}


@app.get("/api/precio-medio", tags=["Consultas"], summary="Precio medio por marca y año")
def precio_medio(marca: Marca | None = None, anio: int | None = Query(None, ge=2000, le=2020)):
    filtro = coches
    if marca:
        filtro = filtro[filtro["brand"] == marca.value]
    if anio:
        filtro = filtro[filtro["year"] == anio]
    if filtro.empty:
        raise HTTPException(404, "No hay coches con esos filtros")
    return {"coches": len(filtro), "precio_medio_gbp": round(filtro["price"].mean())}


@app.get("/api/precio-por-anio/{marca}", tags=["Consultas"],
         summary="Evolución del precio medio por año")
def precio_por_anio(marca: Marca):
    """Precio medio de la marca para cada año. La web lo dibuja como gráfico de barras."""
    filtro = coches[(coches["brand"] == marca.value) & (coches["year"] >= 2010)]
    tabla = filtro.groupby("year")["price"].agg(["mean", "count"])
    return [
        {"anio": int(anio), "precio_medio_gbp": round(fila["mean"]), "coches": int(fila["count"])}
        for anio, fila in tabla.iterrows()
    ]


# =============================================================================
# 7. API: PREDICCIÓN CON EL MODELO DE IA
# =============================================================================
def calcular_precio(marca, modelo_coche, anio, transmision, combustible, km, motor, consumo_kml, impuesto):
    """Usa el modelo para estimar el precio en libras. La usan /api/predecir y las tasaciones."""
    modelos_validos = coches[coches["brand"] == marca]["model"].unique()
    if modelo_coche not in modelos_validos:
        raise HTTPException(404, f"{modelo_coche} no es un modelo de {NOMBRES_MARCAS[marca]}")

    # El modelo se entrenó con las columnas originales del dataset (en inglés,
    # millas y mpg), así que convertimos los datos antes de predecir.
    datos = pd.DataFrame([{
        "model": modelo_coche,
        "year": anio,
        "transmission": transmision,
        "mileage": km / MILLA_A_KM,
        "fuelType": combustible,
        "tax": impuesto,
        "mpg": kml_a_mpg(consumo_kml),
        "engineSize": motor,
        "brand": marca,
    }])
    return float(modelo.predict(datos)[0])


@app.get("/api/predecir", tags=["Predicción"], summary="Estimar el precio de un coche")
def predecir(
    marca: Marca,
    modelo_coche: str = Query(description="Modelo, por ejemplo A3"),
    anio: int = Query(ge=2000, le=2020, description="Año de matriculación"),
    transmision: Transmision = Query(),
    combustible: Combustible = Query(),
    km: int = Query(ge=0, le=500000, description="Kilómetros recorridos"),
    motor: float = Query(gt=0, le=6.6, description="Cilindrada en litros, por ejemplo 1.6"),
    consumo_kml: float = Query(ge=4, le=53, description="Consumo en km por litro"),
    impuesto: int = Query(ge=0, le=600, description="Impuesto anual en libras"),
):
    precio = calcular_precio(marca.value, modelo_coche, anio, transmision.value,
                             combustible.value, km, motor, consumo_kml, impuesto)

    # Para dar contexto: precio medio real de ese modelo y año en los anuncios
    parecidos = coches[(coches["brand"] == marca.value) & (coches["model"] == modelo_coche)
                       & (coches["year"] == anio)]

    return {
        "precio_estimado_gbp": round(precio),
        "anuncios_parecidos": len(parecidos),
        "precio_medio_parecidos_gbp": round(parecidos["price"].mean()) if len(parecidos) else None,
    }


@app.get("/api/evaluacion", tags=["Predicción"], summary="Calidad del modelo con datos de prueba")
def evaluacion():
    """Repite la separación de modelo.py (80 % entrenamiento, 20 % prueba, random_state=42)
    y mide el error del modelo con los coches de prueba, que no vio al entrenar."""
    if "resultado" not in cache_evaluacion:
        X = coches.drop(columns=["price"])
        y = coches["price"]
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        prediccion = modelo.predict(X_test)
        error_medio = mean_absolute_error(y_test, prediccion)
        cache_evaluacion["resultado"] = {
            "coches_entrenamiento": len(X_train),
            "coches_prueba": len(X_test),
            "error_medio_gbp": round(error_medio),
            "error_medio_porcentaje": round(100 * error_medio / y_test.mean(), 1),
            "r2": round(r2_score(y_test, prediccion), 3),
        }
    return cache_evaluacion["resultado"]


cache_evaluacion = {}     # se calcula una vez y se guarda


# =============================================================================
# 8. API: MONEDAS (consumo de una API externa)
# Los precios del dataset están en libras. Para convertirlos pedimos los tipos
# de cambio a Frankfurter, una API gratuita que publica los datos del Banco
# Central Europeo. No necesita registro ni clave.
# =============================================================================
URL_TIPOS_CAMBIO = "https://api.frankfurter.dev/v1/latest?from=GBP&to=EUR,USD,CHF"

MONEDAS = {
    "GBP": {"nombre": "Libra esterlina", "simbolo": "£"},
    "EUR": {"nombre": "Euro", "simbolo": "€"},
    "USD": {"nombre": "Dólar estadounidense", "simbolo": "$"},
    "CHF": {"nombre": "Franco suizo", "simbolo": "CHF"},
}

# Tipos de cambio de reserva, por si no hay internet (así la web nunca falla)
TIPOS_RESERVA = {"GBP": 1.0, "EUR": 1.19, "USD": 1.31, "CHF": 1.10}

# Guardamos los tipos del día para no llamar a la API externa en cada petición
cache_tipos = {"fecha": None, "tipos": None, "fuente": None}


def obtener_tipos_cambio():
    hoy = date.today()
    if cache_tipos["fecha"] == hoy:
        return cache_tipos

    try:
        peticion = urllib.request.Request(URL_TIPOS_CAMBIO, headers={"User-Agent": "proyecto-coches"})
        with urllib.request.urlopen(peticion, timeout=5) as respuesta:
            datos = json.load(respuesta)
        tipos = {"GBP": 1.0, **datos["rates"]}
        cache_tipos.update(fecha=hoy, tipos=tipos, fuente=f"Banco Central Europeo, {datos['date']}")
    except Exception:
        # Sin conexión: usamos los valores de reserva y lo indicamos
        cache_tipos.update(fecha=hoy, tipos=TIPOS_RESERVA, fuente="valores aproximados, sin conexión")

    return cache_tipos


@app.get("/api/monedas", tags=["Monedas"], summary="Monedas disponibles y tipos de cambio")
def monedas():
    """Cuánto vale 1 libra en cada moneda. La web lo usa para mostrar los precios."""
    datos = obtener_tipos_cambio()
    return {
        "fuente": datos["fuente"],
        "monedas": [
            {"codigo": codigo, "nombre": info["nombre"], "simbolo": info["simbolo"],
             "tipo": datos["tipos"][codigo]}
            for codigo, info in MONEDAS.items()
        ],
    }


@app.get("/api/convertir", tags=["Monedas"], summary="Convertir un precio de libras a otra moneda")
def convertir(
    cantidad: float = Query(gt=0, description="Precio en libras"),
    moneda: str = Query("EUR", description="GBP, EUR, USD o CHF"),
):
    moneda = moneda.upper()
    if moneda not in MONEDAS:
        raise HTTPException(404, "Moneda no disponible. Usa GBP, EUR, USD o CHF")
    datos = obtener_tipos_cambio()
    tipo = datos["tipos"][moneda]
    return {
        "libras": cantidad,
        "moneda": moneda,
        "tipo_cambio": tipo,
        "resultado": round(cantidad * tipo, 2),
        "fuente": datos["fuente"],
    }


# =============================================================================
# 9. API: TASACIONES GUARDADAS (CRUD con SQLite)
# Las tasaciones se guardan en el archivo tasaciones.db, que se crea solo.
#   POST   /api/tasaciones       -> crear una tasación
#   GET    /api/tasaciones       -> ver todas
#   GET    /api/tasaciones/{id}  -> ver una
#   PUT    /api/tasaciones/{id}  -> modificarla (se recalcula el precio)
#   DELETE /api/tasaciones/{id}  -> borrarla
# =============================================================================
BASE_DATOS = "tasaciones.db"


def conectar():
    conexion = sqlite3.connect(BASE_DATOS)
    conexion.row_factory = sqlite3.Row      # para leer las filas como diccionarios
    return conexion


# Al arrancar la API creamos la tabla si todavía no existe
with conectar() as conexion:
    conexion.execute("""
        CREATE TABLE IF NOT EXISTS tasaciones (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            nombre TEXT NOT NULL,
            marca TEXT NOT NULL,
            modelo_coche TEXT NOT NULL,
            anio INTEGER NOT NULL,
            transmision TEXT NOT NULL,
            combustible TEXT NOT NULL,
            km INTEGER NOT NULL,
            motor REAL NOT NULL,
            consumo_kml REAL NOT NULL,
            impuesto INTEGER NOT NULL,
            notas TEXT,
            precio_gbp INTEGER NOT NULL,
            fecha TEXT NOT NULL
        )
    """)


# Datos que hay que enviar para crear o modificar una tasación (cuerpo JSON)
class Tasacion(BaseModel):
    nombre: str = Field(min_length=1, max_length=60, examples=["Coche de mi padre"])
    marca: Marca
    modelo_coche: str = Field(examples=["A3"])
    anio: int = Field(ge=2000, le=2020, examples=[2017])
    transmision: Transmision
    combustible: Combustible
    km: int = Field(ge=0, le=500000, examples=[48000])
    motor: float = Field(gt=0, le=6.6, examples=[1.6])
    consumo_kml: float = Field(ge=4, le=53, examples=[20.0])
    impuesto: int = Field(ge=0, le=600, examples=[145])
    notas: str | None = Field(None, max_length=300, examples=["Revisión pasada en 2024"])


def precio_de(t: Tasacion):
    return round(calcular_precio(t.marca.value, t.modelo_coche, t.anio, t.transmision.value,
                                 t.combustible.value, t.km, t.motor, t.consumo_kml, t.impuesto))


def buscar_tasacion(conexion, id_tasacion):
    fila = conexion.execute("SELECT * FROM tasaciones WHERE id = ?", (id_tasacion,)).fetchone()
    if fila is None:
        raise HTTPException(404, f"No existe la tasación {id_tasacion}")
    return dict(fila)


@app.post("/api/tasaciones", tags=["Tasaciones guardadas"], status_code=201,
          summary="Guardar una tasación nueva")
def crear_tasacion(t: Tasacion):
    precio = precio_de(t)
    with conectar() as conexion:
        cursor = conexion.execute(
            """INSERT INTO tasaciones (nombre, marca, modelo_coche, anio, transmision, combustible,
                                       km, motor, consumo_kml, impuesto, notas, precio_gbp, fecha)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (t.nombre, t.marca.value, t.modelo_coche, t.anio, t.transmision.value, t.combustible.value,
             t.km, t.motor, t.consumo_kml, t.impuesto, t.notas, precio,
             datetime.now().strftime("%Y-%m-%d %H:%M")),
        )
        return buscar_tasacion(conexion, cursor.lastrowid)


@app.get("/api/tasaciones", tags=["Tasaciones guardadas"], summary="Ver todas las tasaciones")
def listar_tasaciones():
    with conectar() as conexion:
        filas = conexion.execute("SELECT * FROM tasaciones ORDER BY id DESC").fetchall()
    return [dict(fila) for fila in filas]


@app.get("/api/tasaciones/{id_tasacion}", tags=["Tasaciones guardadas"], summary="Ver una tasación")
def ver_tasacion(id_tasacion: int):
    with conectar() as conexion:
        return buscar_tasacion(conexion, id_tasacion)


@app.put("/api/tasaciones/{id_tasacion}", tags=["Tasaciones guardadas"],
         summary="Modificar una tasación (recalcula el precio)")
def modificar_tasacion(id_tasacion: int, t: Tasacion):
    with conectar() as conexion:
        buscar_tasacion(conexion, id_tasacion)          # da error 404 si no existe
        precio = precio_de(t)
        conexion.execute(
            """UPDATE tasaciones SET nombre = ?, marca = ?, modelo_coche = ?, anio = ?, transmision = ?,
                   combustible = ?, km = ?, motor = ?, consumo_kml = ?, impuesto = ?, notas = ?,
                   precio_gbp = ?, fecha = ?
               WHERE id = ?""",
            (t.nombre, t.marca.value, t.modelo_coche, t.anio, t.transmision.value, t.combustible.value,
             t.km, t.motor, t.consumo_kml, t.impuesto, t.notas, precio,
             datetime.now().strftime("%Y-%m-%d %H:%M"), id_tasacion),
        )
        return buscar_tasacion(conexion, id_tasacion)


@app.delete("/api/tasaciones/{id_tasacion}", tags=["Tasaciones guardadas"], summary="Borrar una tasación")
def borrar_tasacion(id_tasacion: int):
    with conectar() as conexion:
        buscar_tasacion(conexion, id_tasacion)
        conexion.execute("DELETE FROM tasaciones WHERE id = ?", (id_tasacion,))
    return {"mensaje": f"Tasación {id_tasacion} borrada"}
