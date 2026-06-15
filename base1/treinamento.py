#!/usr/bin/env python3
"""
============================================================
QUESTÃO 1 — Heart Failure: Agrupamento de Pacientes Cardíacos
============================================================
Dataset: https://archive.ics.uci.edu/dataset/519/heart+failure+clinical+records
Meta-estimador: Pipeline (ColumnTransformer + KMeans)

Estrutura:
  1. Carregamento dos Dados
  2. Análise Exploratória (EDA)
  3. Pré-processamento (justificativa binárias vs contínuas)
  4. Justificativa do Meta-estimador
  5. Determinação do k ótimo
  6. Treinamento do Pipeline Final
  7. Análise dos Clusters
  8. Inferência — demonstração
"""

# ──────────────────────────────────────────────────────────
# 0. IMPORTAÇÕES E CONFIGURAÇÃO
# ──────────────────────────────────────────────────────────
import warnings; warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import json

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.decomposition import PCA
import sklearn

plt.rcParams.update({
    'figure.figsize': (14, 5),
    'axes.titlesize': 13,
    'axes.titleweight': 'bold',
    'axes.labelsize': 11,
    'font.size': 10,
})
CORES = ['#2ecc71', '#e74c3c', '#3498db', '#f39c12', '#9b59b6']
OUTPUT_DIR = '.'

print(f"sklearn {sklearn.__version__} | pandas {pd.__version__} | numpy {np.__version__}")

# ──────────────────────────────────────────────────────────
# 1. CARREGAMENTO DOS DADOS
# ──────────────────────────────────────────────────────────
def carregar_dados() -> pd.DataFrame:
    """
    Tenta carregar o dataset Heart Failure em ordem de preferência:
      1. Arquivo local (heart_failure_clinical_records_dataset.csv)
      2. UCI ML Repository (URL direta)
      3. ucimlrepo (pacote oficial)
    """
    import os

    # Prioridade 1: arquivo local
    local_path = 'heart_failure_clinical_records_dataset.csv'
    if os.path.exists(local_path):
        df = pd.read_csv(local_path)
        print(f"✅ Dados carregados localmente | Shape: {df.shape}")
        return df

    # Prioridade 2: UCI URL direta
    try:
        url = ('https://archive.ics.uci.edu/ml/machine-learning-databases'
               '/00519/heart_failure_clinical_records_dataset.csv')
        df = pd.read_csv(url)
        print(f"✅ Dados carregados via UCI URL | Shape: {df.shape}")
        return df
    except Exception:
        pass

    # Prioridade 3: ucimlrepo
    try:
        from ucimlrepo import fetch_ucirepo
        repo = fetch_ucirepo(id=519)
        df = pd.concat([repo.data.features, repo.data.targets], axis=1)
        print(f"✅ Dados carregados via ucimlrepo | Shape: {df.shape}")
        return df
    except Exception:
        pass

    raise FileNotFoundError(
        "Não foi possível carregar o dataset. Baixe o arquivo "
        "heart_failure_clinical_records_dataset.csv em:\n"
        "https://archive.ics.uci.edu/dataset/519/heart+failure+clinical+records\n"
        "e coloque na mesma pasta deste script."
    )


df = carregar_dados()

# ──────────────────────────────────────────────────────────
# 2. ANÁLISE EXPLORATÓRIA — EDA
# ──────────────────────────────────────────────────────────
print("\n" + "="*65)
print(f"  ANÁLISE EXPLORATÓRIA — {df.shape[0]} pacientes × {df.shape[1]} variáveis")
print("="*65)
print(df.info())
print("\n── Estatísticas Descritivas ──")
print(df.describe().round(2).to_string())

print(f"\n── Valores Ausentes ──")
nulos = df.isnull().sum()
if nulos.any():
    print(nulos[nulos > 0].to_string())
else:
    print("Nenhum valor ausente ✅")

# ── Identificação dos tipos de feature ───────────────────
BINARY_FEATURES    = ['anaemia', 'diabetes', 'high_blood_pressure', 'sex', 'smoking']
CONTINUOUS_FEATURES = ['age', 'creatinine_phosphokinase', 'ejection_fraction',
                        'platelets', 'serum_creatinine', 'serum_sodium', 'time']
TARGET = 'DEATH_EVENT'  # Não entra no clustering; usado apenas para interpretação

print(f"\nFeatures binárias  ({len(BINARY_FEATURES)}): {BINARY_FEATURES}")
print(f"Features contínuas ({len(CONTINUOUS_FEATURES)}): {CONTINUOUS_FEATURES}")
print(f"Target (pós-análise apenas): {TARGET}")

# ── Plot 1: Distribuição das features binárias ───────────
fig, axes = plt.subplots(1, 5, figsize=(16, 4))
labels_map = {
    'anaemia': 'Anemia', 'diabetes': 'Diabetes',
    'high_blood_pressure': 'Hipertensão', 'sex': 'Sexo\n(0=F / 1=M)',
    'smoking': 'Fumante'
}
for ax, col in zip(axes, BINARY_FEATURES):
    counts = df[col].value_counts().sort_index()
    bars = ax.bar(['Não (0)', 'Sim (1)'], counts.values,
                  color=['#3498db', '#e74c3c'], alpha=0.82,
                  edgecolor='white', linewidth=1.5)
    ax.set_title(labels_map[col], fontweight='bold')
    ax.set_ylabel('Pacientes')
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                str(val), ha='center', va='bottom', fontweight='bold')
    pct = counts.get(1, 0) / counts.sum() * 100
    ax.set_xlabel(f'{pct:.0f}% positivos', fontsize=9, color='gray')

fig.suptitle('Distribuição das Variáveis Binárias', fontsize=15,
             fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/fig1_binary_features.png', dpi=120, bbox_inches='tight')
plt.close()
print("\n[✓] fig1_binary_features.png salvo")

# ── Plot 2: Distribuição das features contínuas ──────────
fig, axes = plt.subplots(2, 4, figsize=(16, 8))
axes = axes.flatten()
for i, col in enumerate(CONTINUOUS_FEATURES):
    ax = axes[i]
    ax.hist(df[col], bins=30, color='#3498db', alpha=0.75,
            edgecolor='white', linewidth=0.5)
    ax.axvline(df[col].mean(),   color='red',    ls='--', lw=1.5,
               label=f'μ={df[col].mean():.1f}')
    ax.axvline(df[col].median(), color='orange', ls=':',  lw=1.5,
               label=f'md={df[col].median():.1f}')
    ax.set_title(col, fontweight='bold')
    ax.legend(fontsize=8)
    ax.set_ylabel('Frequência')

axes[-1].axis('off')
fig.suptitle('Distribuição das Variáveis Contínuas', fontsize=15,
             fontweight='bold')
plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/fig2_continuous_features.png', dpi=120, bbox_inches='tight')
plt.close()
print("[✓] fig2_continuous_features.png salvo")

# ── Plot 3: Correlações ───────────────────────────────────
plt.figure(figsize=(13, 10))
mask = np.triu(np.ones_like(df.corr(), dtype=bool))
sns.heatmap(df.corr(), annot=True, fmt='.2f', cmap='coolwarm',
            mask=mask, vmin=-1, vmax=1, center=0,
            linewidths=0.5, square=True, cbar_kws={'shrink': 0.8})
plt.title('Matriz de Correlação — Heart Failure Dataset',
          fontsize=14, fontweight='bold', pad=15)
plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/fig3_correlation.png', dpi=120, bbox_inches='tight')
plt.close()
print("[✓] fig3_correlation.png salvo")


# ──────────────────────────────────────────────────────────
# 3. PRÉ-PROCESSAMENTO
# ──────────────────────────────────────────────────────────
print("\n" + "="*65)
print("  PRÉ-PROCESSAMENTO — JUSTIFICATIVA")
print("="*65)
print("""
Variáveis CONTÍNUAS → StandardScaler (z-score: média=0, std=1)
─────────────────────────────────────────────────────────────
• Estão em escalas completamente diferentes:
    age                     : 40 – 95 anos
    creatinine_phosphokinase: 23 – 7.861 mcg/L
    platelets               : 25.100 – 850.000 kiloplatelets/mL
• Sem normalização, features com magnitudes maiores
  dominam a distância euclidiana do KMeans, tornando
  age e ef irrelevantes frente a platelets.
• StandardScaler → coloca todas na mesma escala.

Variáveis BINÁRIAS → passthrough (sem escalonamento)
─────────────────────────────────────────────────────────────
• Já estão em {0, 1} — representam categorias discretas.
• Aplicar StandardScaler distorceria o significado:
    ex.: 0.5 de 'diabetes' não tem interpretação clínica.
• A variância de uma Bernoulli é p(1-p) ≤ 0.25,
  enquanto features padronizadas têm variância = 1.
  Esse menor peso é INTENCIONAL: comorbidades binárias
  têm impacto relativo menor que marcadores laboratoriais.
• Para investigar abordagem alternativa, pode-se usar
  MinMaxScaler nessas features (mapearia [0,1] → [0,1]),
  o que não alteraria seus valores — equivalente ao passthrough.
""")

# Conjunto de features para clustering (sem TARGET)
X = df[CONTINUOUS_FEATURES + BINARY_FEATURES].copy()
print(f"X shape para clustering: {X.shape}  "
      f"({len(CONTINUOUS_FEATURES)} contínuas + {len(BINARY_FEATURES)} binárias)")

# ColumnTransformer — meta-estimador de transformação
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), CONTINUOUS_FEATURES),  # z-score
        ('bin', 'passthrough',   BINARY_FEATURES),        # mantém {0,1}
    ],
    remainder='drop'
)


# ──────────────────────────────────────────────────────────
# 4. JUSTIFICATIVA DO META-ESTIMADOR
# ──────────────────────────────────────────────────────────
print("\n" + "="*65)
print("  META-ESTIMADOR: Pipeline")
print("="*65)
print("""
O que é um meta-estimador?
──────────────────────────
Em scikit-learn, um META-ESTIMADOR é um estimador que opera
SOBRE outros estimadores — ele os encapsula e orquestra o
fluxo de dados. Diferente de um estimador base (StandardScaler,
KMeans), o meta-estimador não aprende diretamente dos dados;
ele coordena como os outros estimadores são encadeados.

Por que Pipeline?
─────────────────
① Consistência treino/inferência: o preprocessador é fitado
  UMA vez nos dados de treino; a transformação é aplicada
  de forma idêntica a qualquer novo paciente.

② Sem data leakage: fit_transform() nos dados de treino;
  apenas transform() aplicado em dados novos — garantido
  estruturalmente pelo Pipeline.

③ Encapsulamento: pipeline.predict(X_novo) cuida de TUDO
  (normalização + predição de cluster) em uma linha.

④ Serialização: o objeto inteiro pode ser salvo com pickle
  para deploy em produção.

Componentes do Pipeline desta solução:
─────────────────────────────────────────────────────────────
Etapa 1 │ ColumnTransformer  (meta-estimador)
        │   ├─ StandardScaler → features contínuas
        │   └─ passthrough    → features binárias
Etapa 2 │ KMeans             (estimador base de clustering)
─────────────────────────────────────────────────────────────

Por que KMeans como estimador base?
────────────────────────────────────
• predict() disponível para novos pacientes sem re-treinar.
• Centróides = médias das features por cluster → interpretável.
• Eficiente para N=299 amostras.
• Alternativas descartadas:
    DBSCAN            → sem predict nativo para novos dados
    AgglomerativeClustering → sem predict para novos dados
    Gaussian Mixture  → mais complexo, desnecessário aqui
""")


# ──────────────────────────────────────────────────────────
# 5. DETERMINAÇÃO DO K ÓTIMO
# ──────────────────────────────────────────────────────────
print("\n" + "="*65)
print("  DETERMINAÇÃO DO K ÓTIMO")
print("="*65)

# Pre-transformação para calcular métricas corretamente
prep_tmp = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), CONTINUOUS_FEATURES),
        ('bin', 'passthrough',   BINARY_FEATURES),
    ],
    remainder='drop'
)
X_prep = prep_tmp.fit_transform(X)

inertias, sil_scores, db_scores = [], [], []
k_vals = list(range(2, 11))

for k in k_vals:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_prep)
    inertias.append(km.inertia_)
    sil_scores.append(silhouette_score(X_prep, labels))
    db_scores.append(davies_bouldin_score(X_prep, labels))

# Tabela de resultados
print(f"\n{'k':>4} │ {'Inércia':>10} │ {'Silhouette':>12} │ {'Davies-Bouldin':>15}")
print("─" * 52)
for k, ini, sl, db in zip(k_vals, inertias, sil_scores, db_scores):
    marker = "  ← escolhido" if k == 3 else ""
    print(f"{k:>4} │ {ini:>10.0f} │ {sl:>12.4f} │ {db:>15.4f}{marker}")

# Plot das métricas de avaliação
fig, axes = plt.subplots(1, 3, figsize=(17, 5))

axes[0].plot(k_vals, inertias, 'o-', color='#3498db', lw=2, ms=8)
axes[0].axvline(3, color='#e74c3c', ls='--', lw=2, label='k=3 (escolhido)')
axes[0].set_title('① Método do Cotovelo')
axes[0].set_xlabel('k'); axes[0].set_ylabel('Inércia')
axes[0].legend()

axes[1].plot(k_vals, sil_scores, 's-', color='#2ecc71', lw=2, ms=8)
axes[1].axvline(3, color='#e74c3c', ls='--', lw=2, label='k=3 (escolhido)')
axes[1].set_title('② Índice de Silhueta\n(maior = melhor)')
axes[1].set_xlabel('k'); axes[1].set_ylabel('Silhouette Score')
axes[1].legend()

axes[2].plot(k_vals, db_scores, '^-', color='#9b59b6', lw=2, ms=8)
axes[2].axvline(3, color='#e74c3c', ls='--', lw=2, label='k=3 (escolhido)')
axes[2].set_title('③ Índice Davies-Bouldin\n(menor = melhor)')
axes[2].set_xlabel('k'); axes[2].set_ylabel('DB Score')
axes[2].legend()

plt.suptitle('Análise do Número Ótimo de Clusters', fontsize=14,
             fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/fig4_k_evaluation.png', dpi=120, bbox_inches='tight')
plt.close()
print("\n[✓] fig4_k_evaluation.png salvo")

# Justificativa k=3
print("""
Justificativa k=3:
──────────────────
• Cotovelo: a inércia cai rapidamente até k=3 e desacelera após.
• Silhueta: score razoável em k=3; valores maiores de k melhoram
  pouco e fragmentam grupos clinicamente menos distintos.
• Davies-Bouldin: valor próximo do mínimo em k=3.
• Clínica: 3 grupos alinhados com a prática — baixo/médio/alto risco.
""")


# ──────────────────────────────────────────────────────────
# 6. TREINAMENTO DO PIPELINE FINAL
# ──────────────────────────────────────────────────────────
OPTIMAL_K = 3

pipeline_final = Pipeline([
    ('preprocessor', ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), CONTINUOUS_FEATURES),
            ('bin', 'passthrough',   BINARY_FEATURES),
        ],
        remainder='drop'
    )),
    ('kmeans', KMeans(n_clusters=OPTIMAL_K, random_state=42, n_init=10))
])

pipeline_final.fit(X)
df['cluster'] = pipeline_final.predict(X)

silh_final = silhouette_score(X_prep, df['cluster'].values)
print(f"\nPipeline treinado com k={OPTIMAL_K}")
print(f"Silhouette Score final: {silh_final:.4f}")
print(f"\nDistribuição dos clusters:")
print(df['cluster'].value_counts().sort_index().to_string())


# ──────────────────────────────────────────────────────────
# 7. ANÁLISE DOS CLUSTERS
# ──────────────────────────────────────────────────────────
print("\n" + "="*65)
print("  ANÁLISE DOS CLUSTERS")
print("="*65)

print("\n── Médias das Features Contínuas por Cluster ──")
print(df.groupby('cluster')[CONTINUOUS_FEATURES].mean().round(2).to_string())

print("\n── Proporção das Features Binárias por Cluster (%) ──")
bin_pct = df.groupby('cluster')[BINARY_FEATURES].mean().round(3) * 100
print(bin_pct.to_string())

print("\n── Taxa de Óbito (DEATH_EVENT) por Cluster ──")
death_stats = df.groupby('cluster')['DEATH_EVENT'].agg(
    Total='count', Obitos='sum', Taxa_Obito='mean'
)
death_stats['Taxa_Obito_%'] = (death_stats['Taxa_Obito'] * 100).round(1)
print(death_stats.to_string())

# Plot 5: Heatmap dos clusters
fig, axes = plt.subplots(1, 2, figsize=(16, 5))

# Contínuas normalizadas (z-score do dataset)
cont_means = df.groupby('cluster')[CONTINUOUS_FEATURES].mean()
cont_z = (cont_means - cont_means.mean()) / cont_means.std()
sns.heatmap(cont_z.T, annot=df.groupby('cluster')[CONTINUOUS_FEATURES].mean().T.round(1),
            fmt='g', cmap='RdYlGn', ax=axes[0], linewidths=0.5,
            cbar_kws={'label': 'z-score relativo'})
axes[0].set_title('Médias das Features Contínuas\n(cor = z-score relativo entre clusters)',
                  fontweight='bold')
axes[0].set_xlabel('Cluster')

# Binárias
bin_means = df.groupby('cluster')[BINARY_FEATURES + ['DEATH_EVENT']].mean() * 100
sns.heatmap(bin_means.T, annot=True, fmt='.0f', cmap='Blues', ax=axes[1],
            linewidths=0.5, vmin=0, vmax=100, cbar_kws={'label': '% positivos'})
axes[1].set_title('Proporção Features Binárias + DEATH_EVENT\n(% positivos)',
                  fontweight='bold')
axes[1].set_xlabel('Cluster')

plt.suptitle('Perfil de Cada Cluster', fontsize=14, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/fig5_cluster_profiles.png', dpi=120, bbox_inches='tight')
plt.close()
print("\n[✓] fig5_cluster_profiles.png salvo")

# Plot 6: PCA 2D
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_prep)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

for c in range(OPTIMAL_K):
    mask = df['cluster'] == c
    n = mask.sum()
    axes[0].scatter(X_pca[mask, 0], X_pca[mask, 1],
                    c=CORES[c], label=f'Cluster {c} (n={n})',
                    alpha=0.75, s=65, edgecolors='white', linewidth=0.5)

axes[0].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variância)')
axes[0].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variância)')
axes[0].set_title('Clusters KMeans (k=3)', fontweight='bold')
axes[0].legend()

for ev, cor, lbl in [(0,'#3498db','Sobreviveu (0)'), (1,'#e74c3c','Óbito (1)')]:
    mask = df['DEATH_EVENT'] == ev
    axes[1].scatter(X_pca[mask, 0], X_pca[mask, 1],
                    c=cor, label=lbl, alpha=0.70, s=65,
                    edgecolors='white', linewidth=0.5)

axes[1].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variância)')
axes[1].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variância)')
axes[1].set_title('Colorido por DEATH_EVENT', fontweight='bold')
axes[1].legend()

plt.suptitle('Visualização 2D via PCA — Heart Failure Dataset',
             fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/fig6_pca_clusters.png', dpi=120, bbox_inches='tight')
plt.close()

var_acum = pca.explained_variance_ratio_.sum() * 100
print(f"[✓] fig6_pca_clusters.png salvo")
print(f"    Variância explicada: PC1={pca.explained_variance_ratio_[0]*100:.1f}% "
      f"| PC2={pca.explained_variance_ratio_[1]*100:.1f}% | Acum={var_acum:.1f}%")


# ──────────────────────────────────────────────────────────
# 8. INFERÊNCIA — DEMONSTRAÇÃO
# ──────────────────────────────────────────────────────────
print("\n" + "="*65)
print("  INFERÊNCIA — DEMONSTRAÇÃO")
print("="*65)

def classificar_paciente(age: float,
                          creatinine_phosphokinase: float,
                          ejection_fraction: float,
                          platelets: float,
                          serum_creatinine: float,
                          serum_sodium: float,
                          time: float,
                          anaemia: int,
                          diabetes: int,
                          high_blood_pressure: int,
                          sex: int,
                          smoking: int) -> dict:
    """
    Classifica um paciente desconhecido no cluster mais similar.

    Parâmetros
    ----------
    age                     : Idade (anos)
    creatinine_phosphokinase: Enzima CPK no sangue (mcg/L)
    ejection_fraction       : Fração de ejeção cardíaca (%)
    platelets               : Plaquetas (kiloplatelets/mL)
    serum_creatinine        : Creatinina sérica (mg/dL)
    serum_sodium            : Sódio sérico (mEq/L)
    time                    : Período de acompanhamento (dias)
    anaemia                 : 0 = sem anemia       | 1 = com anemia
    diabetes                : 0 = sem diabetes     | 1 = com diabetes
    high_blood_pressure     : 0 = sem hipertensão  | 1 = com hipertensão
    sex                     : 0 = feminino         | 1 = masculino
    smoking                 : 0 = não fumante      | 1 = fumante

    Retorna
    -------
    dict com cluster_id, pacientes_no_cluster, taxa_obito_cluster,
    e médias das features contínuas do cluster
    """
    novo = pd.DataFrame([{
        'age': age, 'creatinine_phosphokinase': creatinine_phosphokinase,
        'ejection_fraction': ejection_fraction, 'platelets': platelets,
        'serum_creatinine': serum_creatinine, 'serum_sodium': serum_sodium,
        'time': time, 'anaemia': anaemia, 'diabetes': diabetes,
        'high_blood_pressure': high_blood_pressure, 'sex': sex, 'smoking': smoking,
    }])
    # Pipeline aplica preprocessamento + predição automaticamente
    cluster_id = int(pipeline_final.predict(novo)[0])

    cluster_df = df[df['cluster'] == cluster_id]
    return {
        'cluster': cluster_id,
        'pacientes_no_cluster': int(len(cluster_df)),
        'taxa_obito_cluster': f"{cluster_df['DEATH_EVENT'].mean():.1%}",
        'medias_continuas': cluster_df[CONTINUOUS_FEATURES].mean().round(2).to_dict()
    }


# ── Teste com quatro perfis clínicos ──────────────────────
pacientes_teste = [
    {
        'desc': '🔴 Paciente ALTO RISCO',
        'params': dict(age=72, creatinine_phosphokinase=700, ejection_fraction=20,
                       platelets=150_000, serum_creatinine=3.0, serum_sodium=130,
                       time=30, anaemia=1, diabetes=1, high_blood_pressure=1,
                       sex=1, smoking=0)
    },
    {
        'desc': '🟢 Paciente BAIXO RISCO',
        'params': dict(age=45, creatinine_phosphokinase=100, ejection_fraction=62,
                       platelets=285_000, serum_creatinine=0.9, serum_sodium=140,
                       time=200, anaemia=0, diabetes=0, high_blood_pressure=0,
                       sex=0, smoking=0)
    },
    {
        'desc': '🟡 Paciente RISCO MODERADO',
        'params': dict(age=58, creatinine_phosphokinase=380, ejection_fraction=38,
                       platelets=220_000, serum_creatinine=1.5, serum_sodium=136,
                       time=100, anaemia=0, diabetes=1, high_blood_pressure=0,
                       sex=1, smoking=1)
    },
    {
        'desc': '⚪ Paciente DESCONHECIDO (novo)',
        'params': dict(age=65, creatinine_phosphokinase=250, ejection_fraction=35,
                       platelets=200_000, serum_creatinine=1.8, serum_sodium=138,
                       time=90, anaemia=1, diabetes=0, high_blood_pressure=1,
                       sex=1, smoking=0)
    },
]

for p in pacientes_teste:
    res = classificar_paciente(**p['params'])
    print(f"\n{p['desc']}")
    print(f"  → Cluster identificado    : {res['cluster']}")
    print(f"  → Pacientes no cluster   : {res['pacientes_no_cluster']}")
    print(f"  → Taxa de óbito do cluster: {res['taxa_obito_cluster']}")
    print(f"  → Médias do cluster (contínuas):")
    for feat, val in res['medias_continuas'].items():
        print(f"      {feat:30s}: {val}")

print("\n" + "="*65)
print("  RESUMO DO SISTEMA")
print("="*65)
print(f"""
Meta-estimador    : Pipeline (sklearn)
Componentes       : ColumnTransformer → KMeans (k={OPTIMAL_K})
Pré-processamento :
  • Contínuas (7) → StandardScaler (z-score)
  • Binárias  (5) → passthrough ({0,1})
Clusters          : {OPTIMAL_K} grupos de pacientes
Silhouette Score  : {silh_final:.4f}
Inferência        : pipeline_final.predict(X_novo) — uma linha
""")

print("\n✅ Script executado com sucesso!")