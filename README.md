# Tasador de coches de segunda mano

Proyecto final de Big Data I. Aplicamos la metodología CRISP-DM a un dataset de
96.918 anuncios de coches usados del Reino Unido y desplegamos un modelo que
estima el precio mediante una API hecha con FastAPI y una web.

## Cómo arrancarlo

1. Instalar las dependencias (solo la primera vez): `uv sync`
2. Si no existe `modelo.pkl` (no se sube a GitHub porque ocupa unos 150 MB), generarlo:
   `uv run python modelo.py`
3. Arrancar la API: `uv run uvicorn api:app --reload`
4. Abrir en el navegador:
   - Web: http://127.0.0.1:8000
   - Documentación de la API: http://127.0.0.1:8000/docs

## Estructura

| Archivo | Para qué sirve |
|---|---|
| `comprension.py` | Fase 2: exploración del dataset (tipos, vacíos, duplicados, estadísticas) |
| `preparacion.py` | Fase 3: une los 9 CSV de `data/` y limpia los datos en `data/coches.csv` |
| `modelo.py` | Fases 4 y 5: entrena el Random Forest, lo evalúa y lo guarda en `modelo.pkl` |
| `api.py` | Fase 6: la API (FastAPI) y las páginas de la web |
| `web/` | Páginas HTML, estilos (CSS) y JavaScript de la web |
| `tasaciones.db` | Base de datos SQLite con las tasaciones guardadas (se crea sola) |

## Fases de CRISP-DM

1. **Comprensión del negocio**: estimar el precio de mercado de un coche usado para
   ayudar a particulares, concesionarios y portales de anuncios.
2. **Comprensión de los datos**: dataset "100,000 UK Used Car Data set" (Kaggle),
   9 CSV, uno por marca. 10 columnas, 4 de ellas categóricas.
3. **Preparación**: unión de archivos, duplicados, años fuera de 2000-2020, motores
   de 0 litros, consumos imposibles y categorías con muy pocos casos.
   De 99.187 filas quedan 96.918.
4. **Modelado**: Pipeline con OneHotEncoder y RandomForestRegressor (50 árboles).
5. **Evaluación**: 80 % entrenamiento y 20 % prueba. Métricas: error medio (MAE) y R².
   Se pueden ver en la web, en la página "El proyecto".
6. **Despliegue**: API con FastAPI.

## Peticiones de la API

| Método | Ruta | Descripción |
|---|---|---|
| GET | `/api/resumen` | Resumen de los datos |
| GET | `/api/catalogo` | Catálogo de columnas |
| GET | `/api/marcas` | Marcas con su número de anuncios |
| GET | `/api/modelos/{marca}` | Modelos de una marca |
| GET | `/api/ficha/{marca}/{modelo}` | Valores típicos de un modelo |
| GET | `/api/coches/{marca}` | Buscar anuncios con filtros |
| GET | `/api/precio-medio` | Precio medio por marca y año |
| GET | `/api/precio-por-anio/{marca}` | Evolución del precio por año |
| GET | `/api/predecir` | Precio estimado por el modelo |
| GET | `/api/evaluacion` | Calidad del modelo con los datos de prueba |
| GET | `/api/monedas` | Tipos de cambio (API externa Frankfurter) |
| GET | `/api/convertir` | Convertir un precio de libras a otra moneda |
| POST | `/api/tasaciones` | Guardar una tasación |
| GET | `/api/tasaciones` | Ver todas las tasaciones |
| GET | `/api/tasaciones/{id}` | Ver una tasación |
| PUT | `/api/tasaciones/{id}` | Modificar una tasación (recalcula el precio) |
| DELETE | `/api/tasaciones/{id}` | Borrar una tasación |

## Funcionalidades adicionales

- Modelo de IA entrenado y validado (Random Forest).
- Enriquecimiento con una API externa: tipos de cambio del Banco Central Europeo a
  través de Frankfurter (https://frankfurter.dev), sin registro. Si no hay internet,
  se usan tipos aproximados.
- CRUD completo (POST, GET, PUT, DELETE).
- Persistencia en SQLite.
- Interfaz de usuario: web con 5 páginas (Inicio, Tasar mi coche, Mercado,
  Mis tasaciones y El proyecto). El consumo se muestra en km/L y la distancia en km.
