from enum import Enum

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Path, Query
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import HTMLResponse, RedirectResponse

# ---------------------------------------------------------------------------
# 1. DATOS Y MODELO
# ---------------------------------------------------------------------------
coches = pd.read_csv("data/coches.csv")
modelo = joblib.load("modelo.pkl")

# Más adelante: aquí se podrá conectar la base de datos SQLite
# y añadir la conversión de libras a euros.


# ---------------------------------------------------------------------------
# 2. OPCIONES FIJAS (salen como DESPLEGABLES en /docs)
# ---------------------------------------------------------------------------
class Marca(str, Enum):
    audi = "audi"
    bmw = "bmw"
    ford = "ford"
    hyundai = "hyundi"   # en el dataset viene escrito "hyundi"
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


# ---------------------------------------------------------------------------
# 3. TEXTO DE PORTADA (se ve arriba del todo en /docs)
# ---------------------------------------------------------------------------
DESCRIPCION = """
## 🚗 ¿Cuánto vale un coche de segunda mano?

Esta API usa **96.918 coches reales** del Reino Unido (años 2000 a 2020)
y un modelo de **Random Forest** para estimar su precio.

### 👉 Cómo usarla, paso a paso
1. Abre un apartado (por ejemplo **Predicción**) haciendo clic en él.
2. Rellena los campos. Las marcas, la transmisión y el combustible son **desplegables**.
3. Pulsa el botón azul **Execute** y mira el resultado en *Response body*.

### 🧭 Orden recomendado
| Paso | Apartado | Para qué sirve |
|---|---|---|
| 1 | `/resumen` | Ver de un vistazo qué hay en los datos |
| 2 | `/marcas` | Ver las marcas y cuántos coches tiene cada una |
| 3 | `/modelos/{marca}` | Ver qué modelos puedes escribir en la predicción |
| 4 | `/precio-medio` | Comparar precios por marca y año |
| 5 | `/predecir` | Calcular el precio estimado de **tu** coche |

💷 Todos los precios están en **libras (£)**.
"""

APARTADOS = [
    {"name": "1. Información", "description": "Qué datos tiene la API. Empieza por aquí."},
    {"name": "2. Consultas", "description": "Busca coches y compara precios medios."},
    {"name": "3. Predicción", "description": "🤖 El modelo de IA calcula el precio de un coche."},
]

app = FastAPI(
    title="🚗 API de precios de coches",
    description=DESCRIPCION,
    version="1.0",
    openapi_tags=APARTADOS,
    docs_url=None,   # quitamos el /docs de serie para usar el nuestro, más limpio
)

# Estilo para /docs: esconde el código técnico (Curl, URL y esquemas)
# y deja solo los campos para rellenar y el resultado.
ESTILO = """
<style>
  /* 1) Escondemos todo lo que es "código técnico" */
  .curl-command, .request-url,                    /* bloque Curl y URL de la petición */
  .responses-table:not(.live-responses-table),    /* ejemplos de respuesta en JSON */
  .live-responses-table thead,                    /* cabecera Code / Details */
  .live-responses-table .response-col_status,     /* el número 200 / 404 */
  .response-col_description > div:has(> pre.microlight),  /* Response headers */
  .parameter__type, .parameter__in, .parameter__extension, /* string (query), maximum... */
  .version-stamp, .information-container .info hgroup a,  /* etiquetas 1.0, OAS y enlace */
  .btn.download-contents, .download-contents, .copy-to-clipboard
  { display: none !important; }

  /* 2) El resultado sale como una tarjeta verde, sin colores de código */
  .live-responses-table .highlight-code pre {
    background: #e9f7ef !important; color: #14532d !important;
    border-left: 6px solid #22c55e; border-radius: 10px;
    font-family: "Segoe UI", Arial, sans-serif !important; font-size: 17px !important;
  }
  .live-responses-table .highlight-code pre span,
  .live-responses-table .highlight-code pre code { color: inherit !important; font-family: inherit !important; }

  /* 3) Títulos más grandes y de color */
  .swagger-ui .info .title { color: #1f4e79; }
  .swagger-ui .opblock-tag { font-size: 22px; color: #1f4e79; }
</style>
"""


@app.get("/docs", include_in_schema=False)
def documentacion():
    pagina = get_swagger_ui_html(
        openapi_url="/openapi.json",
        title="🚗 API de precios de coches",
        swagger_ui_parameters={
            "defaultModelsExpandDepth": -1,   # oculta la sección "Schemas" del final
            "tryItOutEnabled": True,          # los campos se pueden rellenar sin pulsar nada
            "docExpansion": "list",           # muestra todos los apartados ordenados
        },
    )
    html = pagina.body.decode().replace("</head>", ESTILO + "</head>")
    return HTMLResponse(html)


# Función de ayuda: escribe un precio bonito, por ejemplo 15230 -> "15.230 £"
def formato_libras(precio: float) -> str:
    return f"{round(precio):,} £".replace(",", ".")


# ---------------------------------------------------------------------------
# 4. INFORMACIÓN
# ---------------------------------------------------------------------------
@app.get("/", include_in_schema=False)
def inicio():
    # Al abrir http://127.0.0.1:8000 te manda directo a la documentación
    return RedirectResponse(url="/docs")


@app.get("/resumen", tags=["1. Información"], summary="Resumen de los datos")
def resumen():
    """Te dice cuántos coches hay, de qué años y qué valores puedes usar en cada campo."""
    return {
        "total_coches": len(coches),
        "años": f"de {coches['year'].min()} a {coches['year'].max()}",
        "precio_mas_barato": formato_libras(coches["price"].min()),
        "precio_mas_caro": formato_libras(coches["price"].max()),
        "precio_medio": formato_libras(coches["price"].mean()),
        "marcas": sorted(coches["brand"].unique().tolist()),
        "transmisiones": sorted(coches["transmission"].unique().tolist()),
        "combustibles": sorted(coches["fuelType"].unique().tolist()),
    }


@app.get("/marcas", tags=["1. Información"], summary="Marcas disponibles")
def marcas():
    """Lista de marcas con cuántos coches hay de cada una, de más a menos."""
    conteo = coches["brand"].value_counts()
    return [{"marca": marca, "coches": int(total)} for marca, total in conteo.items()]


@app.get("/modelos/{marca}", tags=["1. Información"], summary="Modelos de una marca")
def modelos(marca: Marca = Path(description="Elige la marca en el desplegable")):
    """Modelos que puedes escribir en el campo **model** de la predicción."""
    lista = sorted(coches[coches["brand"] == marca.value]["model"].unique().tolist())
    return {"marca": marca.value, "total_modelos": len(lista), "modelos": lista}


# ---------------------------------------------------------------------------
# 5. CONSULTAS
# ---------------------------------------------------------------------------
@app.get("/coches/{marca}", tags=["2. Consultas"], summary="Ver coches de una marca")
def coches_por_marca(
    marca: Marca = Path(description="Elige la marca en el desplegable"),
    limite: int = Query(10, ge=1, le=100, description="Cuántos coches quieres ver (de 1 a 100)"),
):
    """Enseña algunos coches reales de la marca elegida, con su precio."""
    filtro = coches[coches["brand"] == marca.value].head(limite)
    return [
        {
            "modelo": fila["model"],
            "año": int(fila["year"]),
            "precio": formato_libras(fila["price"]),
            "kilometraje_millas": int(fila["mileage"]),
            "transmision": fila["transmission"],
            "combustible": fila["fuelType"],
            "motor_litros": fila["engineSize"],
        }
        for _, fila in filtro.iterrows()
    ]


@app.get("/precio-medio", tags=["2. Consultas"], summary="Precio medio por marca y año")
def precio_medio(
    marca: Marca | None = Query(None, description="Opcional. Déjalo vacío para ver todas las marcas"),
    year: int | None = Query(None, ge=2000, le=2020, description="Opcional. Año entre 2000 y 2020"),
):
    """Calcula el precio medio. Puedes filtrar por marca, por año, por las dos cosas o por ninguna."""
    filtro = coches
    if marca:
        filtro = filtro[filtro["brand"] == marca.value]
    if year:
        filtro = filtro[filtro["year"] == year]
    if filtro.empty:
        raise HTTPException(404, "No hay coches con esos filtros. Prueba con otro año.")
    return {
        "marca": marca.value if marca else "todas",
        "año": year if year else "todos",
        "coches_encontrados": len(filtro),
        "precio_medio": formato_libras(filtro["price"].mean()),
    }


# ---------------------------------------------------------------------------
# 6. PREDICCIÓN CON EL MODELO DE IA
# ---------------------------------------------------------------------------
@app.get("/predecir", tags=["3. Predicción"], summary="🤖 Calcular el precio de un coche")
def predecir(
    brand: Marca = Query(description="1️⃣ Marca del coche"),
    model: str = Query(description="2️⃣ Modelo. Mira los válidos en /modelos/{marca}", examples=["A3"]),
    year: int = Query(ge=2000, le=2020, description="3️⃣ Año de matriculación (2000 a 2020)", examples=[2017]),
    transmission: Transmision = Query(description="4️⃣ Tipo de cambio"),
    fuelType: Combustible = Query(description="5️⃣ Combustible"),
    mileage: int = Query(ge=0, le=300000, description="6️⃣ Millas recorridas", examples=[30000]),
    engineSize: float = Query(gt=0, le=6.6, description="7️⃣ Tamaño del motor en litros (ej. 1.6)", examples=[1.6]),
    mpg: float = Query(ge=10, le=150, description="8️⃣ Consumo: millas por galón (ej. 55)", examples=[55.4]),
    tax: int = Query(ge=0, le=600, description="9️⃣ Impuesto anual de circulación en £", examples=[145]),
):
    """Rellena los 9 campos y pulsa **Execute**. El modelo te dará el precio estimado."""
    # Comprobamos que el modelo existe para esa marca y, si no, damos una pista
    modelos_validos = coches[coches["brand"] == brand.value]["model"].unique()
    if model not in modelos_validos:
        raise HTTPException(
            404,
            f"'{model}' no es un modelo de {brand.value}. "
            f"Prueba con alguno de estos: {', '.join(sorted(modelos_validos)[:10])}...",
        )

    datos = pd.DataFrame([{
        "model": model, "year": year, "transmission": transmission.value,
        "mileage": mileage, "fuelType": fuelType.value, "tax": tax,
        "mpg": mpg, "engineSize": engineSize, "brand": brand.value,
    }])
    precio = modelo.predict(datos)[0]

    return {
        "resultado": f"Un {brand.value} {model} de {year} vale unos {formato_libras(precio)}",
        "precio_estimado": formato_libras(precio),
        "coche": {
            "marca": brand.value, "modelo": model, "año": year,
            "transmision": transmission.value, "combustible": fuelType.value,
            "millas": mileage, "motor_litros": engineSize,
        },
    }