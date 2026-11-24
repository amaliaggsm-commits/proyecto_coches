import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

coches = pd.read_csv("data/coches.csv")

X = coches.drop(columns=["price"])
y = coches["price"]

categoricas = ["model", "transmission", "fuelType", "brand"]

preprocesado = ColumnTransformer(
    [("cat", OneHotEncoder(handle_unknown="ignore"), categoricas)],
    remainder="passthrough",
)

modelo = Pipeline([
    ("preprocesado", preprocesado),
    ("rf", RandomForestRegressor(n_estimators=50, min_samples_leaf=2, n_jobs=-1, random_state=42)),
])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Entrenando...")
modelo.fit(X_train, y_train)

pred = modelo.predict(X_test)
print("Error medio (MAE): £", round(mean_absolute_error(y_test, pred)))
print("R2:", round(r2_score(y_test, pred), 3))

joblib.dump(modelo, "modelo.pkl")
print("Modelo guardado en modelo.pkl")