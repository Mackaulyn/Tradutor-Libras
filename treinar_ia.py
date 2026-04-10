import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import pickle

# 1. Carregar os dados
data = pd.read_csv('dados_libras.csv')

# 2. Separar a etiqueta (A, B, etc) das coordenadas
X = data.iloc[:, 1:].values # Todas as colunas de números
y = data.iloc[:, 0].values  # A primeira coluna (as letras)

# 3. Dividir em dados de treino e teste (para ver se a IA está bem mesmo)
X_treino, X_teste, y_treino, y_teste = train_test_split(X, y, test_size=0.2, stratify=y)

# 4. Criar e treinar a IA (Usando o algoritmo Random Forest)
modelo = RandomForestClassifier()
modelo.fit(X_treino, y_treino)

# 5. Testar a precisão
previsoes = modelo.predict(X_teste)
score = accuracy_score(y_teste, previsoes)
print(f"✅ Treinamento concluído! Precisão: {score * 100:.2f}%")

# 6. Salvar o "cérebro" treinado
with open('modelo_libras.p', 'wb') as f:
    pickle.dump(modelo, f)