import pandas as pd

marcas = ["audi", "bmw", "ford", "hyundi", "merc", "skoda", "toyota", "vauxhall", "vw"]

dfs = []
for m in marcas:
    df = pd.read_csv(f"data/{m}.csv")
    df = df.rename(columns={"tax(£)": "tax"})
    df["brand"] = m
    dfs.append(df)

coches = pd.concat(dfs, ignore_index=True)
coches["model"] = coches["model"].str.strip()

# Limpieza
coches = coches.drop_duplicates()
coches = coches[(coches["year"] >= 2000) & (coches["year"] <= 2020)]
coches = coches[coches["engineSize"] > 0]
coches = coches[(coches["mpg"] >= 10) & (coches["mpg"] <= 150)]
coches = coches[coches["transmission"] != "Other"]
coches = coches[~coches["fuelType"].isin(["Other", "Electric"])]
print("Filas tras la limpieza:", coches.shape)

coches.to_csv("data/coches.csv", index=False)
print("Guardado en data/coches.csv")