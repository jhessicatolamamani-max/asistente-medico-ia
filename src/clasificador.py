from sklearn.ensemble import RandomForestClassifier

def entrenar_clasificador(df, columnas, etiqueta):
    modelo = RandomForestClassifier()
    modelo.fit(df[columnas], df[etiqueta])
    return modelo
