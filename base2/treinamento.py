import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# 1. PREPARAÇÃO DOS DADOS
# ============================================================

# Carregando os dados (o separador do dataset da UCI é o ponto e vírgula)
df_red = pd.read_csv("winequality-red.csv", sep=";")
df_white = pd.read_csv("winequality-white.csv", sep=";")

# Criando uma coluna para distinguir os tipos de vinho antes de juntar
df_red['wine_type'] = 0    # 0 = Vinho Tinto
df_white['wine_type'] = 1  # 1 = Vinho Branco

# Montando o arquivo único com todos os dados e nomes das colunas
df_completo = pd.concat([df_red, df_white], ignore_index=True)

# Salvando o arquivo consolidado em disco (atende ao pedido de "montar um arquivo")
df_completo.to_csv("wine_quality_completo.csv", index=False)
print(f"Arquivo consolidado salvo com {df_completo.shape[0]} linhas e {df_completo.shape[1]} colunas.\n")

# Separando as variáveis preditoras (X) e a classe alvo (y)
X = df_completo.drop('quality', axis=1)
y = df_completo['quality']

# Dividindo em treino (70%) e teste (30%), com stratify para manter a proporção das classes
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# ============================================================
# 2. DEFINIÇÃO DOS METAESTIMADORES
# ============================================================

modelos = {
    "Random Forest": RandomForestClassifier(random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    "AdaBoost": AdaBoostClassifier(random_state=42)
}

resultados = {}

# ============================================================
# 3. TREINAMENTO E AVALIAÇÃO
# ============================================================

for nome, modelo in modelos.items():

    # a) Fluxo de procedimentos até o treinamento do modelo (Pipeline)
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', modelo)
    ])

    # Treinando o modelo
    pipeline.fit(X_train, y_train)

    # Gerando previsões para avaliação
    y_pred = pipeline.predict(X_test)

    # b) Cálculo das métricas
    acc_global = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='weighted')

    # Matriz de confusão para calcular acurácia por classe
    cm = confusion_matrix(y_test, y_pred)
    classes_unicas = sorted(y_test.unique())

    # Acurácia por classe: diagonal (acertos) / total real daquela classe (soma da linha)
    # np.divide trata o caso de alguma classe não aparecer no teste (evita divisão por zero)
    soma_linhas = cm.sum(axis=1)
    acc_por_classe = np.divide(
        cm.diagonal(), soma_linhas,
        out=np.zeros_like(cm.diagonal(), dtype=float),
        where=soma_linhas != 0
    )
    acc_dict = {f"Qualidade {cls}": round(acc, 4) for cls, acc in zip(classes_unicas, acc_por_classe)}

    resultados[nome] = {
        "Acurácia Global": acc_global,
        "F1-Score (Weighted)": f1,
        "Acurácia por Classe": acc_dict,
        "Matriz de Confusão": cm,
        "Classes": classes_unicas
    }

# ============================================================
# 4. EXIBINDO OS RESULTADOS
# ============================================================

print("=== AVALIAÇÃO DOS METAESTIMADORES ===\n")
for nome, metricas in resultados.items():
    print(f"Modelo: {nome}")
    print(f"  Acurácia Global: {metricas['Acurácia Global']:.4f}")
    print(f"  F1-Score: {metricas['F1-Score (Weighted)']:.4f}")
    print(f"  Acurácia por Classe: {metricas['Acurácia por Classe']}")
    print(f"  Classes (ordem da matriz): {metricas['Classes']}")
    print(f"  Matriz de Confusão:\n{metricas['Matriz de Confusão']}")
    print("-" * 50)

# ============================================================
# 5. SELEÇÃO DO MELHOR MODELO E JUSTIFICATIVA (item c)
# ============================================================

# Critério de seleção: F1-score ponderado, por considerar o desbalanceamento
# das classes de qualidade (poucas amostras nas notas extremas, como 3 e 9)
melhor_modelo = max(resultados, key=lambda k: resultados[k]["F1-Score (Weighted)"])

print("\n=== MODELO SELECIONADO PARA IMPLANTAÇÃO ===")
print(f"Modelo: {melhor_modelo}")
print(f"F1-Score (Weighted): {resultados[melhor_modelo]['F1-Score (Weighted)']:.4f}")
print(f"Acurácia Global: {resultados[melhor_modelo]['Acurácia Global']:.4f}")

print("""
Justificativa:
O modelo selecionado apresentou o melhor F1-score ponderado entre os três
metaestimadores avaliados. Essa métrica foi escolhida como critério principal
porque o problema possui forte desbalanceamento de classes: notas extremas de
qualidade (3 e 9) possuem muito poucas amostras em relação às notas centrais
(5, 6 e 7), e a acurácia global por si só tende a "esconder" o mau desempenho
nessas classes minoritárias.

Além do F1-score, a acurácia por classe (extraída da matriz de confusão) foi
analisada para verificar como o modelo se comporta tanto nas classes
majoritárias quanto nas raras — informação essencial para decidir sobre a
implantação, já que um modelo com alta acurácia global mas desempenho muito
baixo em classes raras pode não ser aceitável dependendo do contexto de uso.

Modelos baseados em ensembles de árvores (Random Forest e Gradient Boosting)
costumam ser mais robustos nesse cenário do que o AdaBoost, que é mais
sensível a ruído e outliers e tende a "ignorar" classes muito raras. Por isso,
entre os avaliados, o modelo escolhido combina bom desempenho geral com maior
estabilidade entre as classes, sendo o mais indicado para um módulo de
inferência em produção.
""")    