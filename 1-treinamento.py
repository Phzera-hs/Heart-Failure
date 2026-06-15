import os
import math
import pickle
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import silhouette_score


# 1- Configurações

PATH = "Data/heart_failure_clinical_records_dataset.csv"
PASTA_MODELOS = "Models"

os.makedirs(PASTA_MODELOS, exist_ok=True)


# 2- Definir colunas

COLUNAS_NUM = [
    "age",
    "creatinine_phosphokinase",
    "ejection_fraction",
    "platelets",
    "serum_creatinine",
    "serum_sodium",
    "time"
]

COLUNAS_BIN = [
    "anaemia",
    "diabetes",
    "high_blood_pressure",
    "sex",
    "smoking",
    "DEATH_EVENT"
]

#! Mantive DEATH_EVENT porque o objetivo é descobrir grupos históricos
#! e não prever óbito diretamente

#? Se fosse um sistema de apoio clínico em produção talvez removesse


# 3- Carregar dados

print("Carregando dataset...")

df = pd.read_csv(PATH)

print(f"Registros: {df.shape[0]}")
print(f"Atributos: {df.shape[1]}")


# 4- Validar dados

print("\nVerificando valores nulos...")
print(df.isnull().sum())

if df.isnull().sum().sum() > 0:
    print("\nPreenchendo nulos com mediana...")
    for col in COLUNAS_NUM:
        df[col] = df[col].fillna(df[col].median())


print("\nValidando colunas binárias...")

for col in COLUNAS_BIN:
    valores = sorted(df[col].unique())
    print(f"{col}: {valores}")

#! As binárias já estão em {0,1}
#! Não normalizar evita perder interpretação


# 5- Separar tipos

dados_num = df[COLUNAS_NUM].copy()
dados_bin = df[COLUNAS_BIN].copy()


# 6- Normalizar numéricas

print("\nNormalizando numéricas...")

normalizador = MinMaxScaler()
dados_num_norm = normalizador.fit_transform(dados_num)
dados_num_norm = pd.DataFrame(dados_num_norm, columns=COLUNAS_NUM)

pickle.dump(normalizador, open(f"{PASTA_MODELOS}/normalizador.pkl", "wb"))
print("Normalizador salvo")


# 7- Montar base final

dados = pd.concat([dados_num_norm, dados_bin], axis=1)
colunas_treino = dados.columns.tolist()

pickle.dump(colunas_treino, open(f"{PASTA_MODELOS}/colunas_treino.pkl", "wb"))
print("\nShape final:", dados.shape)


# 8- Escolher K

print("\nCalculando melhor número de clusters...")

inercia = []
silhouette = []
K = range(2, 11)

for k in K:
    modelo = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = modelo.fit_predict(dados)

    inercia.append(modelo.inertia_)
    silhouette.append(silhouette_score(dados, labels))

resultado_k = pd.DataFrame({
    "k": list(K),
    "inercia": inercia,
    "silhouette": silhouette
})

print("\nResultado:")
print(resultado_k)

melhor_k = resultado_k.loc[resultado_k["silhouette"].idxmax(), "k"]
print(f"\nMelhor K: {melhor_k}")

#! Escolhi silhouette porque mede separação + coesão
#! para clusterização costuma ser mais objetiva que olhar gráfico


# 9- Plot

plt.figure(figsize=(8, 5))
plt.plot(list(K), silhouette, marker="o")

plt.title("Silhouette Score")
plt.xlabel("Clusters")
plt.ylabel("Score")
plt.grid()

plt.savefig(f"{PASTA_MODELOS}/silhouette.png", dpi=200)
plt.close()


# 10- Treinar modelo final

print("\nTreinando modelo final...")

cluster = KMeans(n_clusters=int(melhor_k), random_state=42, n_init=20)
cluster.fit(dados)

pickle.dump(cluster, open(f"{PASTA_MODELOS}/cluster_heart.pkl", "wb"))
print("Modelo salvo")


# 11- Perfil dos clusters

centroides = pd.DataFrame(cluster.cluster_centers_, columns=colunas_treino)
centroides_num = pd.DataFrame(
    normalizador.inverse_transform(centroides[COLUNAS_NUM]), 
    columns=COLUNAS_NUM
)
centroides_bin = centroides[COLUNAS_BIN].round().astype(int)

perfil_clusters = pd.concat([centroides_num, centroides_bin], axis=1)
perfil_clusters.index.name = "cluster"

pickle.dump(perfil_clusters, open(f"{PASTA_MODELOS}/perfil_clusters.pkl", "wb"))

print("\nPerfil dos grupos:")
print(perfil_clusters.round(2))

print("\nPacientes por grupo:")
print(pd.Series(cluster.labels_).value_counts().sort_index())

print("\nArquivos gerados:")
print("- cluster_heart.pkl")
print("- normalizador.pkl")
print("- colunas_treino.pkl")
print("- perfil_clusters.pkl")
print("- silhouette.png")