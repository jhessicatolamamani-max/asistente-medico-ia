from sklearn.cluster import KMeans

def segmentar(df, columnas, n_clusters=3):
    modelo = KMeans(n_clusters=n_clusters, random_state=42)
    df['grupo'] = modelo.fit_predict(df[columnas])
    return df, modelo
