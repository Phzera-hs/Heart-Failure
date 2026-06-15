import pickle
import pandas as pd
import numpy as np

# 1- Configurações
COLUNAS_NUM = [
    "age", "creatinine_phosphokinase", "ejection_fraction", 
    "platelets", "serum_creatinine", "serum_sodium", "time"
]

COLUNAS_BIN = [
    "anaemia", "diabetes", "high_blood_pressure", "sex", "smoking", "DEATH_EVENT"
]

DESCRICOES = {
    "age": "Idade",
    "creatinine_phosphokinase": "CPK",
    "ejection_fraction": "Fração de ejeção",
    "platelets": "Plaquetas",
    "serum_creatinine": "Creatinina sérica",
    "serum_sodium": "Sódio sérico",
    "time": "Tempo acompanhamento",
    "anaemia": "Anemia",
    "diabetes": "Diabetes",
    "high_blood_pressure": "Hipertensão",
    "sex": "Sexo",
    "smoking": "Fumante",
    "DEATH_EVENT": "Óbito"
}


# 2- Carregar Artefatos
print("Carregando modelo...")

with open("Models/cluster_heart.pkl", "rb") as f:
    modelo = pickle.load(f)

with open("Models/normalizador.pkl", "rb") as f:
    normalizador = pickle.load(f)

with open("Models/colunas_treino.pkl", "rb") as f:
    colunas_treino = pickle.load(f)

with open("Models/perfil_clusters.pkl", "rb") as f:
    perfil_clusters = pickle.load(f)

print("Modelo carregado")


# 3- Dados do Novo Paciente
novo_paciente = {
    "age": 68,
    "creatinine_phosphokinase": 280,
    "ejection_fraction": 32,
    "platelets": 230000,
    "serum_creatinine": 1.7,
    "serum_sodium": 132,
    "time": 110,
    "anaemia": 1,
    "diabetes": 0,
    "high_blood_pressure": 1,
    "sex": 1,
    "smoking": 0
}

#! Durante inferência o desfecho ainda é desconhecido
#! Mantive valor neutro apenas para projetar no cluster histórico
#? Se fosse um sistema de apoio clínico em produção talvez removesse
novo_paciente["DEATH_EVENT"] = 0


# 4- Pré-Processamento
dados_num = pd.DataFrame([novo_paciente], columns=COLUNAS_NUM)
dados_bin = pd.DataFrame([novo_paciente], columns=COLUNAS_BIN)

dados_num_norm = normalizador.transform(dados_num)
dados_num_norm = pd.DataFrame(dados_num_norm, columns=COLUNAS_NUM)

paciente = pd.concat([dados_num_norm, dados_bin], axis=1)
paciente = paciente.reindex(columns=colunas_treino, fill_value=0)


# 5- Inferência e Métricas de Distância
cluster = int(modelo.predict(paciente)[0])
distancias = np.linalg.norm(modelo.cluster_centers_ - paciente.values, axis=1)
perfil = perfil_clusters.iloc[cluster]


# 6- Exibição dos Resultados
print("\n" + "=" * 55)
print("RESULTADO DA INFERÊNCIA")
print("=" * 55)

print(f"\nPaciente pertence ao Cluster {cluster}")
print(f"Distância centroide: {distancias[cluster]:.4f}")

print("\nPerfil médio do grupo")
for col in COLUNAS_NUM:
    valor = novo_paciente[col]
    media = perfil[col]
    print(f"{DESCRICOES[col]:25} Paciente={valor:<10} Grupo={media:.2f}")

print("\nVariáveis binárias")
for col in COLUNAS_BIN:
    valor = novo_paciente[col]
    grupo = int(perfil[col])
    igual = "✓" if valor == grupo else "✗"
    print(f"{DESCRICOES[col]:25} Paciente={valor} Grupo={grupo} {igual}")


# 7- Interpretação Clinica Simples
print("\nInterpretação:")

if perfil["DEATH_EVENT"] == 1 and perfil["ejection_fraction"] < 35:
    texto = "Grupo historicamente associado a maior risco clínico"
elif perfil["ejection_fraction"] < 35:
    texto = "Grupo com tendência de fração de ejeção reduzida"
elif perfil["high_blood_pressure"] == 1 and perfil["diabetes"] == 1:
    texto = "Grupo com presença frequente de comorbidades"
else:
    texto = "Grupo com perfil clínico mais estável"

print(texto)

#? KMeans não prevê risco, apenas posiciona o paciente em um grupo semelhante
print("\nResumo")
resultado = {
    "cluster": cluster,
    "distancia": round(float(distancias[cluster]), 4),
    "perfil": texto
}
print(resultado)