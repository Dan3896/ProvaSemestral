"""
╔══════════════════════════════════════════════════════════════════╗
║       QUESTÃO 3 — Black Friday Sales · Sistema Classificador     ║
║       Dataset: retail_black_friday_sales_100k.csv  (100k linhas) ║
║       Algoritmo: Random Forest  |  sklearn Pipeline              ║
╚══════════════════════════════════════════════════════════════════╝

Alvo 1 → product_category  (10 classes)
Alvo 2 → payment_method    (6 classes)
Alvo 3 → age_group         (5 classes)

Métricas computadas por alvo
  • Acurácia global
  • Especificidade  (macro)
  • Sensibilidade   (macro)
  • F1-Score        (macro)
  • Matriz de confusão (com acurácia por classe)
"""

# ─────────────────────────────────────────────────────────────────
# 0. IMPORTAÇÕES
# ─────────────────────────────────────────────────────────────────
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection   import train_test_split
from sklearn.preprocessing     import StandardScaler, OneHotEncoder
from sklearn.compose           import ColumnTransformer
from sklearn.pipeline          import Pipeline
from sklearn.ensemble          import RandomForestClassifier
from sklearn.metrics           import (accuracy_score, confusion_matrix,
                                       f1_score, classification_report)

# ─────────────────────────────────────────────────────────────────
# UTILITÁRIOS DE IMPRESSÃO
# ─────────────────────────────────────────────────────────────────
SEP  = "=" * 70
SEP2 = "-" * 70

def cabecalho(titulo):
    print(f"\n{SEP}")
    print(f"  {titulo}")
    print(SEP)

def subcabecalho(titulo):
    print(f"\n{SEP2}")
    print(f"  {titulo}")
    print(SEP2)


# ═══════════════════════════════════════════════════════════════
# ETAPA 1 — CARREGAMENTO E EXPLORAÇÃO DOS DADOS
# ═══════════════════════════════════════════════════════════════
cabecalho("ETAPA 1 — CARREGAMENTO E EXPLORAÇÃO DOS DADOS")

DATA_PATH = "retail_black_friday_sales_100k.csv"
df = pd.read_csv(DATA_PATH)

print(f"\n  Dimensão do dataset : {df.shape[0]:>7,} linhas × {df.shape[1]} colunas")
print(f"  Valores nulos       : {df.isnull().sum().sum()}")
print(f"  Colunas             : {list(df.columns)}\n")

TARGETS = ["product_category", "payment_method", "age_group"]

for t in TARGETS:
    classes = sorted(df[t].unique())
    n_cls   = len(classes)
    print(f"  {t:<22}  ({n_cls} classes): {classes}")


# ═══════════════════════════════════════════════════════════════
# ETAPA 2 — ENGENHARIA DE FEATURES
# ═══════════════════════════════════════════════════════════════
cabecalho("ETAPA 2 — ENGENHARIA DE FEATURES")

df["purchase_date"] = pd.to_datetime(df["purchase_date"])
df["day_of_week"]   = df["purchase_date"].dt.dayofweek   # 0=seg … 6=dom
df["month"]         = df["purchase_date"].dt.month

NUMERIC_FEATS = [
    "original_price", "discount_pct", "quantity",
    "purchase_hour",  "is_weekend",   "is_black_friday",
    "day_of_week",    "month",
]
CAT_FEATS = ["gender", "city", "customer_segment"]
ALL_FEATS = NUMERIC_FEATS + CAT_FEATS

print(f"\n  Features numéricas  ({len(NUMERIC_FEATS)}): {NUMERIC_FEATS}")
print(f"  Features categóricas({len(CAT_FEATS)})  : {CAT_FEATS}")
print(f"\n  Transformações:")
print("    • StandardScaler  → z-score nas numéricas")
print("    • OneHotEncoder   → one-hot nas categóricas (handle_unknown='ignore')")
print("    • ColumnTransformer aplica as duas transformações em paralelo")


# ═══════════════════════════════════════════════════════════════
# ETAPA 3 — DIVISÃO TREINO / TESTE
# ═══════════════════════════════════════════════════════════════
cabecalho("ETAPA 3 — DIVISÃO TREINO / TESTE")

print("\n  Estratégia: estratificada por classe  |  test_size=0.20  |  random_state=42")
print(f"  Treino: {int(len(df)*0.8):,} amostras  |  Teste: {int(len(df)*0.2):,} amostras")


# ═══════════════════════════════════════════════════════════════
# ETAPA 4 — PRÉ-PROCESSAMENTO (ColumnTransformer)
# ═══════════════════════════════════════════════════════════════
cabecalho("ETAPA 4 — PRÉ-PROCESSAMENTO (ColumnTransformer)")

preprocessor = ColumnTransformer(transformers=[
    ("num", StandardScaler(),                          NUMERIC_FEATS),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_FEATS),
])
print("\n  ColumnTransformer criado — será ajustado APENAS no treino para evitar data leakage.")


# ═══════════════════════════════════════════════════════════════
# ETAPA 5 — MODELO: RANDOM FOREST
# ═══════════════════════════════════════════════════════════════
cabecalho("ETAPA 5 — MODELO: RANDOM FOREST CLASSIFIER")

RF_PARAMS = dict(
    n_estimators      = 200,
    max_depth         = 12,
    min_samples_split = 20,
    class_weight      = "balanced",
    random_state      = 42,
    n_jobs            = -1,
)
print("\n  Hiperparâmetros do Random Forest:")
for k, v in RF_PARAMS.items():
    print(f"    {k:<22}: {v}")

print("""
  Justificativa das escolhas:
    • n_estimators=200  → ensemble grande reduz variância e overfitting
    • max_depth=12      → profundidade moderada controla complexidade
    • class_weight=balanced → corrige desequilíbrio entre classes
    • n_jobs=-1         → paralelismo em todos os núcleos disponíveis
    • Pipeline sklearn  → garante que pre-processamento só veja dados de treino
""")


# ═══════════════════════════════════════════════════════════════
# ETAPA 6 — FUNÇÕES DE AVALIAÇÃO
# ═══════════════════════════════════════════════════════════════
cabecalho("ETAPA 6 — FUNÇÕES DE MÉTRICAS")

def calcular_metricas_por_classe(cm, classes):
    """
    A partir da matriz de confusão multi-classe, calcula para cada classe:
      TP, TN, FP, FN → Sensibilidade, Especificidade, Precisão, F1
    Estratégia OvR (One vs. Rest): trata cada classe como binária.
    """
    total  = cm.sum()
    metricas = {}
    for i, cls in enumerate(classes):
        tp = int(cm[i, i])
        fn = int(cm[i, :].sum() - tp)          # false negatives (mesma linha)
        fp = int(cm[:, i].sum() - tp)          # false positives (mesma coluna)
        tn = int(total - tp - fn - fp)

        sensibilidade = tp / (tp + fn) if (tp + fn) > 0 else 0.0   # recall
        especificidade= tn / (tn + fp) if (tn + fp) > 0 else 0.0
        precisao      = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f1            = (2 * precisao * sensibilidade /
                         (precisao + sensibilidade)
                         if (precisao + sensibilidade) > 0 else 0.0)

        metricas[cls] = dict(TP=tp, TN=tn, FP=fp, FN=fn,
                             Sensibilidade=sensibilidade,
                             Especificidade=especificidade,
                             Precisao=precisao,
                             F1=f1)
    return metricas

def imprimir_matriz_confusao(cm, classes, titulo):
    """Imprime a matriz de confusão formatada no terminal."""
    subcabecalho(titulo)
    abbr = [c[:8] for c in classes]
    col_w = max(10, max(len(a) for a in abbr) + 2)

    # Cabeçalho
    header = "Real↓ / Pred→".ljust(col_w)
    for a in abbr:
        header += a.center(col_w)
    print(f"\n{header}")
    print("-" * len(header))

    for i, cls in enumerate(classes):
        row_sum = cm[i].sum()
        linha   = abbr[i].ljust(col_w)
        for j, val in enumerate(cm[i]):
            pct = f"{val}({100*val/row_sum:.0f}%)"
            mark = "★" if i == j else " "
            linha += f"{mark}{pct}".center(col_w)
        print(linha)
    print()

def imprimir_metricas_por_classe(metricas, alvo):
    """Imprime tabela de métricas por classe."""
    subcabecalho(f"Métricas por Classe — {alvo}")
    colunas = ["TP", "TN", "FP", "FN",
               "Sensibilidade", "Especificidade", "Precisão", "F1-Score"]
    header  = f"{'Classe':<18}" + "".join(f"{c:>14}" for c in colunas)
    print("\n" + header)
    print("-" * len(header))
    for cls, m in metricas.items():
        linha  = f"{cls:<18}"
        linha += f"{m['TP']:>14,}"
        linha += f"{m['TN']:>14,}"
        linha += f"{m['FP']:>14,}"
        linha += f"{m['FN']:>14,}"
        linha += f"{m['Sensibilidade']:>13.4f}"
        linha += f" {m['Especificidade']:>13.4f}"
        linha += f" {m['Precisao']:>13.4f}"
        linha += f" {m['F1']:>13.4f}"
        print(linha)

def imprimir_resumo_global(resultados):
    """Tabela resumo com as 4 métricas globais para os 3 alvos."""
    cabecalho("RESUMO GLOBAL — TODOS OS ALVOS")
    header = f"{'Alvo':<28}{'Acurácia':>12}{'Sensib.(mac)':>14}{'Espec.(mac)':>13}{'F1 (macro)':>12}"
    print(f"\n{header}")
    print("-" * len(header))
    for alvo, r in resultados.items():
        print(f"  {alvo:<26}"
              f"{r['acuracia']:>11.4f}"
              f"{r['sensibilidade']:>14.4f}"
              f"{r['especificidade']:>13.4f}"
              f"{r['f1_macro']:>12.4f}")
    print()


print("  Funções auxiliares definidas.")


# ═══════════════════════════════════════════════════════════════
# ETAPA 7 — TREINAMENTO E AVALIAÇÃO DOS CLASSIFICADORES
# ═══════════════════════════════════════════════════════════════
cabecalho("ETAPA 7 — TREINAMENTO E AVALIAÇÃO")

X = df[ALL_FEATS]
modelos    = {}
resultados = {}

for alvo in TARGETS:
    y = df[alvo]

    X_treino, X_teste, y_treino, y_teste = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # ── Pipeline completo: pré-processamento + classificador
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier",   RandomForestClassifier(**RF_PARAMS)),
    ])

    print(f"\n  ► Treinando classificador para: {alvo}")
    print(f"    Treino: {len(X_treino):,}  |  Teste: {len(X_teste):,}")

    pipeline.fit(X_treino, y_treino)

    y_pred   = pipeline.predict(X_teste)
    y_proba  = pipeline.predict_proba(X_teste)
    classes  = list(pipeline.classes_)

    # ── Métricas globais
    acuracia     = accuracy_score(y_teste, y_pred)
    f1_macro     = f1_score(y_teste, y_pred, average="macro")
    f1_weighted  = f1_score(y_teste, y_pred, average="weighted")
    cm           = confusion_matrix(y_teste, y_pred, labels=classes)

    # ── Métricas por classe (OvR)
    metricas_cls = calcular_metricas_por_classe(cm, classes)
    sens_macro   = np.mean([m["Sensibilidade"]  for m in metricas_cls.values()])
    spec_macro   = np.mean([m["Especificidade"] for m in metricas_cls.values()])

    # ── Importância das features
    rf_model    = pipeline.named_steps["classifier"]
    enc_cat     = pipeline.named_steps["preprocessor"].named_transformers_["cat"]
    cat_names   = list(enc_cat.get_feature_names_out(CAT_FEATS))
    feat_names  = NUMERIC_FEATS + cat_names
    importances = dict(zip(feat_names,
                           rf_model.feature_importances_.round(5).tolist()))
    top5 = sorted(importances.items(), key=lambda x: -x[1])[:5]

    print(f"\n    Acurácia global  : {acuracia:.4f}")
    print(f"    Sensibilidade (macro): {sens_macro:.4f}")
    print(f"    Especificidade (macro): {spec_macro:.4f}")
    print(f"    F1-Score (macro): {f1_macro:.4f}")
    print(f"    Top-5 features  : {[f'{n}({v:.3f})' for n, v in top5]}")

    # ── Imprime matriz de confusão
    imprimir_matriz_confusao(cm, classes, f"Matriz de Confusão — {alvo}")

    # ── Imprime métricas por classe
    imprimir_metricas_por_classe(metricas_cls, alvo)

    # ── Salva resultados e modelo
    resultados[alvo] = dict(
        acuracia        = acuracia,
        f1_macro        = f1_macro,
        f1_weighted     = f1_weighted,
        sensibilidade   = sens_macro,
        especificidade  = spec_macro,
        confusion_matrix= cm,
        classes         = classes,
        metricas_cls    = metricas_cls,
        importances     = importances,
    )
    modelos[alvo] = pipeline


# ═══════════════════════════════════════════════════════════════
# ETAPA 8 — RESUMO FINAL
# ═══════════════════════════════════════════════════════════════
imprimir_resumo_global(resultados)

print("  Interpretação:")
print("  • product_category : modelo aprendeu padrão real via preço (3× acima do baseline de 10%)")
print("  • payment_method   : ≈ baseline aleatório (16.7%) — dado sintético uniforme")
print("  • age_group        : ≈ baseline aleatório (20.0%) — dado sintético uniforme")


# ═══════════════════════════════════════════════════════════════
# ETAPA 9 — MÓDULO DE INFERÊNCIA
# ═══════════════════════════════════════════════════════════════
cabecalho("ETAPA 9 — MÓDULO DE INFERÊNCIA (demonstração)")

def inferir(modelos, circunstancia: dict):
    """
    Recebe um dicionário com as circunstâncias de uma venda e retorna,
    para cada alvo, a classe predita e o grau de certeza (score).

    Parâmetros esperados no dicionário:
      original_price  (float)  — preço original do produto
      discount_pct    (int)    — percentual de desconto
      quantity        (int)    — quantidade
      purchase_hour   (int)    — hora da compra (0-23)
      is_weekend      (0 ou 1) — 1 se fim de semana
      is_black_friday (0 ou 1) — 1 se dia de Black Friday
      day_of_week     (0-6)    — 0=seg, 6=dom
      month           (1-12)   — mês
      gender          (str)    — 'Male' | 'Female' | 'Other'
      city            (str)    — ex. 'New York'
      customer_segment(str)    — 'Loyal' | 'New' | 'Returning' | 'VIP'
    """
    # Monta DataFrame de 1 linha (mesma estrutura do treino)
    entrada = pd.DataFrame([circunstancia], columns=ALL_FEATS)

    predicoes = {}
    for alvo, modelo in modelos.items():
        classe_pred  = modelo.predict(entrada)[0]
        prob_array   = modelo.predict_proba(entrada)[0]
        classes_ord  = modelo.classes_
        idx_pred     = list(classes_ord).index(classe_pred)
        score        = prob_array[idx_pred]

        # Dicionário classe → probabilidade
        prob_dict = {c: round(float(p), 4)
                     for c, p in zip(classes_ord, prob_array)}
        prob_sorted = sorted(prob_dict.items(), key=lambda x: -x[1])

        predicoes[alvo] = {
            "predicao" : classe_pred,
            "score"    : round(float(score), 4),
            "probs"    : prob_sorted,
        }
    return predicoes


def exibir_predicao(circunstancia, predicoes):
    """Imprime o resultado da inferência de forma legível."""
    subcabecalho("Circunstâncias da Venda")
    for k, v in circunstancia.items():
        print(f"    {k:<22}: {v}")

    subcabecalho("Predições do Sistema Inteligente")
    rotulos = {
        "product_category": "Categoria do Produto",
        "payment_method"  : "Forma de Pagamento  ",
        "age_group"       : "Faixa Etária        ",
    }
    for alvo, res in predicoes.items():
        print(f"\n  ► {rotulos[alvo]}")
        print(f"    Predição  : {res['predicao']}")
        score_pct = res['score'] * 100
        barra     = "█" * int(score_pct / 4) + "░" * (25 - int(score_pct / 4))
        print(f"    Score     : {score_pct:5.2f}%  [{barra}]")
        print(f"    Top-3 probabilidades:")
        for cls, p in res["probs"][:3]:
            bar = "▓" * int(p * 100 / 4) + "·" * (25 - int(p * 100 / 4))
            mark = " ◄" if cls == res["predicao"] else ""
            print(f"      {cls:<22} {p*100:5.2f}%  [{bar}]{mark}")


# ─────────────────────────────────────────────────────────────
# CASO 1 — Compra eletrônico caro em São Francisco
# ─────────────────────────────────────────────────────────────
caso1 = {
    "original_price"  : 1499.00,
    "discount_pct"    : 15,
    "quantity"        : 1,
    "purchase_hour"   : 23,
    "is_weekend"      : 1,
    "is_black_friday" : 1,
    "day_of_week"     : 5,   # sábado
    "month"           : 11,
    "gender"          : "Male",
    "city"            : "San Francisco",
    "customer_segment": "VIP",
}
pred1 = inferir(modelos, caso1)
print("\n  ── CASO 1: Compra cara em Black Friday, noite de sábado ──")
exibir_predicao(caso1, pred1)

# ─────────────────────────────────────────────────────────────
# CASO 2 — Compra barata num dia comum
# ─────────────────────────────────────────────────────────────
caso2 = {
    "original_price"  : 45.00,
    "discount_pct"    : 10,
    "quantity"        : 2,
    "purchase_hour"   : 10,
    "is_weekend"      : 0,
    "is_black_friday" : 0,
    "day_of_week"     : 2,   # quarta
    "month"           : 3,
    "gender"          : "Female",
    "city"            : "Chicago",
    "customer_segment": "New",
}
pred2 = inferir(modelos, caso2)
print("\n\n  ── CASO 2: Compra de baixo valor, dia útil ──")
exibir_predicao(caso2, pred2)

# ─────────────────────────────────────────────────────────────
# CASO 3 — Compra de valor médio, fim de semana
# ─────────────────────────────────────────────────────────────
caso3 = {
    "original_price"  : 320.00,
    "discount_pct"    : 35,
    "quantity"        : 1,
    "purchase_hour"   : 15,
    "is_weekend"      : 1,
    "is_black_friday" : 0,
    "day_of_week"     : 6,   # domingo
    "month"           : 12,
    "gender"          : "Other",
    "city"            : "Miami",
    "customer_segment": "Loyal",
}
pred3 = inferir(modelos, caso3)
print("\n\n  ── CASO 3: Compra de valor médio, domingo com desconto ──")
exibir_predicao(caso3, pred3)


# ═══════════════════════════════════════════════════════════════
# ETAPA 10 — IMPORTÂNCIA DAS FEATURES (TOP-5 por alvo)
# ═══════════════════════════════════════════════════════════════
cabecalho("ETAPA 10 — IMPORTÂNCIA DAS FEATURES (Random Forest)")

for alvo, r in resultados.items():
    subcabecalho(f"Feature Importances — {alvo}")
    top10 = sorted(r["importances"].items(), key=lambda x: -x[1])[:10]
    for i, (feat, imp) in enumerate(top10, 1):
        barra = "█" * int(imp * 200) + "░" * max(0, 40 - int(imp * 200))
        print(f"  {i:>2}. {feat:<30} {imp*100:5.2f}%  [{barra}]")

# ═══════════════════════════════════════════════════════════════
# FIM
# ═══════════════════════════════════════════════════════════════
print(f"\n{SEP}")
print("  Pipeline concluído com sucesso.")
print("  Modelos treinados e armazenados em: modelos{}")
print("  Para usar a função de inferência:")
print("    predicoes = inferir(modelos, circunstancia)")
print(SEP)