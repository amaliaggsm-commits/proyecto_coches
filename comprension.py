import pandas as pd

coches = pd.read_csv("data/coches.csv")

print("Filas y columnas:", coches.shape)

print("\nTipos de cada columna:")
print(coches.dtypes)

print("\nValores vacíos por columna:")
print(coches.isnull().sum())

print("\nFilas duplicadas:", coches.duplicated().sum())

print("\nEstadísticas de las columnas numéricas:")
print(coches.describe().round(1))

print("\nCoches por marca:")
print(coches["brand"].value_counts())

print("\nCoches por transmisión:")
print(coches["transmission"].value_counts())

print("\nCoches por combustible:")
print(coches["fuelType"].value_counts())