import pandas as pd
import numpy as np 
from sklearn.preprocessing import MinMaxScaler
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import KFold, cross_val_score, RandomizedSearchCV, cross_validate
from imblearn.pipeline import Pipeline
import pickle

# leitura da base de dados
dados = pd.read_csv('bank-full.csv', sep=";")

# separacao categoricos, numericos e binarios
dados_numericos = dados[["age", "balance", "day", "duration", "campaign", "pdays", "previous"]]
dados_categoricos = dados[["job", "marital", "education", "contact", "month", "poutcome"]]
dados_binarios = dados[["default", "housing", "loan", "y"]]

# tratamento dos dados binarios
dados_binarios = dados_binarios.replace({'No': 0, 'no': 0, 'Yes': 1, 'yes': 1})

# tratar os dados categoricos com get_dummies
df_categoricos_tratados = pd.get_dummies(dados_categoricos, dtype=int)

# Pipeline

# Normalizacao dos dados numericos
scaler = MinMaxScaler()
dados_numericos_normalizados = scaler.fit_transform(dados_numericos)

#  BALANCEAMENTO

# Separar dados atributos e dados classe (o classe é só o y (target))
dados_atributos = dados_binarios.drop(columns=["y"])

# Aqui força ele a entender que o y é inteiro, tava dando erro na leitura ai conseguimos forçar o pandar a ler o y como int
dados_classe = dados_binarios['y'].astype(int)

# primeiro valida se esta balanceado ou nao. 
print(dados_classe.value_counts())

# como eu havia separado tudo antes, para balancear eu tenho que juntar tudo novamente
df_numericos = pd.DataFrame(dados_numericos_normalizados, columns=dados_numericos.columns)
dados_tratados = pd.concat([df_numericos, df_categoricos_tratados, dados_atributos], axis=1)


# CROSS VALIDATION - Validação cruzada E HIPERPARAMETRIZAÇÃO

# 1. Definir os domínios para os hiperparâmetros (com 'rf__' na frente indicando o Random Forest)
rf_grid = {
    'rf__n_estimators': [int(x) for x in np.linspace(start=10, stop=100, num=10)],
    'rf__criterion': ['gini', 'entropy'],
    'rf__min_samples_split': [int(x) for x in np.linspace(start=2, stop=10, num=2)],
    'rf__max_depth': [int(x) for x in np.linspace(start=10, stop=100, num=20)],
    'rf__max_features': ['sqrt', 'log2']
}

# 2. Criar o Pipeline Seguro (Garante que o SMOTE só seja aplicado no Treino de cada Fold)
# fold = fatia de dados para estudo do algoritmo
pipeline_seguro = Pipeline([
    ('smote', SMOTE(random_state=42)),
    ('rf', RandomForestClassifier(random_state=42))
])

# 3. aqui ja começamos a fazer o cross validation
rf_hyperparameters = RandomizedSearchCV(
    estimator=pipeline_seguro, # Passamos o pipeline com o balanceador integrado
    param_distributions=rf_grid,
    n_iter=10,
    cv=3, # A validação cruzada acontece aqui! (K-Fold = 3)
    verbose=2,
    n_jobs=-1,
    random_state=42
)

# 4. balanceamento real e oficial (Acontece de forma automática e segura dentro do 'fit')
rf_hyperparameters.fit(dados_tratados, dados_classe)

# Mostrar o resultado da hiperparametrização
#print("Melhores parâmetros encontrados:")
#print(rf_hyperparameters.best_params_)

# TREINAMENTO DO MODELO


# 1. Limpar o prefixo 'rf__' dos melhores parâmetros encontrados

# Aqui, ele esta fazendo uma limpeza nos nomes dos parametros, ai ele vem e remove o prefixo rf__ 
# no caso, antes era "rf__n_estimators" e depois fica "n_estimators"
# fazemos isso a randomforestclassifier so reconhece o nome original dos hiperparametros, se deixarmos sem essa limpeza
# o código não ia rodar falando que o rf__n_... não existe

melhores_parametros = {chave.replace('rf__', ''): valor for chave, valor in rf_hyperparameters.best_params_.items()}

# 2. Instanciar o modelo final otimizado com a configuração vencedora
rf_otimizado = RandomForestClassifier(**melhores_parametros, random_state=42)

# 3. Recriar o Pipeline Seguro (Crucial para avaliar com SMOTE corretamente)
pipeline_final = Pipeline([
    ('smote', SMOTE(random_state=42)),
    ('rf', rf_otimizado)
])

# 4. Testar o modelo com cross validation

# Aqui usamos pipeline_final em vez de rf diretamente para evitar Data Leakage

scoring = ['precision_macro', 'recall_macro', 'f1_macro', 'accuracy'] 

score_cross = cross_validate(
    pipeline_final,
    dados_tratados, # Nossos dados ORIGINAIS limpos
    dados_classe,   # Nossa classe ORIGINAL (0 e 1)
    scoring=scoring,
    cv=10,          # 10 fatias de prova
    verbose=1,
    n_jobs=-1 
)

print(f"Precision: {score_cross['test_precision_macro'].mean() * 100:.2f}%")
print(f"Recall:    {score_cross['test_recall_macro'].mean() * 100:.2f}%")
print(f"F1-Score:  {score_cross['test_f1_macro'].mean() * 100:.2f}%")
print(f"Accuracy:  {score_cross['test_accuracy'].mean() * 100:.2f}%\n")

# 5. O Treinamento = ao que o o prof fez no " fertility_rf = rf.fit(dados_Atibutos, dados_Classes) "

# Agora que já validamos que o modelo é bom, vamos treiná-lo com 100% dos dados para salvar
# Como o modelo final em produção precisa "ver" a base toda balanceada:

balanceador_final = SMOTE(random_state=42)
X_final_balanceado, y_final_balanceado = balanceador_final.fit_resample(dados_tratados, dados_classe)

random_forest_rf = rf_otimizado.fit(X_final_balanceado, y_final_balanceado)

# salvar o modelo treinado

pickle.dump(random_forest_rf, open('random-forest-rf.pkl', 'wb'))

print("Modelo salvo. ")

# salvar este modelo para saber como normalizar os novos dados
pickle.dump(scaler, open('scaler.pkl', 'wb'))

#salvar o nome das colunas que o modelo quer receber
pickle.dump(dados_tratados.columns, open('colunas_treino.pkl', 'wb'))