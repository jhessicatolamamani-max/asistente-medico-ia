import pandas as pd
import numpy as np

def cargar_datos(archivo):
    return pd.read_csv(archivo)

def generar_pacientes(n=100):
    np.random.seed(42)
    return pd.DataFrame({
        "edad": np.random.randint(18, 90, n),
        "glucosa": np.random.normal(100, 20, n).astype(int),
        "presion": np.random.normal(120, 15, n).astype(int),
        "riesgo": np.random.choice(["bajo", "medio", "alto"], n, p=[0.5, 0.3, 0.2])
    })
