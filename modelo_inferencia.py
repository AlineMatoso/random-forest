import pandas as pd
import pickle

# 1. Carregar os artefatos gerados no treinamento
modelo = pickle.load(open('random-forest-rf.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))
colunas_treino = pickle.load(open('colunas_treino.pkl', 'rb'))

# 2. Criar a nova instância como um DataFrame do Pandas (com os nomes das colunas)
colunas_originais = ["age", "job", "marital", "education", "default", "balance", "housing", "loan", "contact", "day", "month", "duration", "campaign", "pdays", "previous", "poutcome"]
nova_instancia = [54, "management", "married", "tertiary", "no", 0, "no", "no", "unknown", 5, "may", 120, 2, -1, 0, "unknown"]

# Transformamos a lista solta em uma tabela de 1 linha
df_novo = pd.DataFrame([nova_instancia], columns=colunas_originais)

# 3. Separar as colunas (Exatamente como fizemos no treino)
cols_numericas = ["age", "balance", "day", "duration", "campaign", "pdays", "previous"]
cols_categoricas = ["job", "marital", "education", "contact", "month", "poutcome"]
cols_binarias = ["default", "housing", "loan"]

# 4. Tratar Binários
df_binarios = df_novo[cols_binarias].replace({'No': 0, 'no': 0, 'Yes': 1, 'yes': 1})

# 5. Tratar Categóricos (get_dummies)
df_categoricos = pd.get_dummies(df_novo[cols_categoricas], dtype=int)

# 6. Normalizar Numéricos 
df_numericos = pd.DataFrame(scaler.transform(df_novo[cols_numericas]), columns=cols_numericas)

# 7. Juntar tudo na mesma linha
df_tratado = pd.concat([df_numericos, df_categoricos, df_binarios], axis=1)

# 8. O Alinhamento de Colunas
# Esta função garante que a nova linha tenha EXATAMENTE as mesmas colunas do treinamento.
# As categorias que faltarem (ex: job_admin) sao preenchidas com 0.
df_final = df_tratado.reindex(columns=colunas_treino, fill_value=0)

# 9. Previsao do novo modelo
resultado = modelo.predict(df_final)
probabilidades = modelo.predict_proba(df_final)

print("\n--- RESULTADO DA INFERÊNCIA ---")
print(f"As classes do modelo são: {modelo.classes_}")
print(f"Probabilidades Calculadas: {probabilidades[0]}")
print(f"Previsão Final (Target): {resultado[0]}")