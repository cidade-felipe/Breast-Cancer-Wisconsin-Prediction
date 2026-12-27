# Decisões e resultados da modelagem

Este documento registra as escolhas e os resultados que estavam salvos em `notebooks/models.ipynb`. Os números abaixo são os outputs existentes no notebook; não foram recalculados nesta documentação.

## Objetivo e classes

A tarefa é classificar o diagnóstico do dataset Breast Cancer Wisconsin Diagnostic. No pré-processamento, `M` (maligno) foi codificado como classe `1` e `B` (benigno) como classe `0`. Por isso, o ranking prioriza o recall da classe `1`, para comparar a capacidade de identificar os casos malignos.

## Fluxo de dados

1. `notebooks/preprocessed.ipynb` baixa o dataset pelo KaggleHub, prepara os atributos e grava `features.pkl` e `target.pkl` em `data/pickle/`.
2. `notebooks/models.ipynb` carrega esses objetos e separa treino e teste com `test_size=0.30`, `stratify=target` e `random_state=42`.
3. O conjunto de teste tem 171 observações: 107 da classe `0` e 64 da classe `1`.
4. Os algoritmos são ajustados com e sem escalonamento, quando essa comparação foi implementada.
5. O relatório final calcula as métricas de teste e validação cruzada estratificada de cinco folds. Os folds usam apenas o conjunto de treino.

## Decisões de avaliação

- **Métrica principal do ranking:** média do recall da classe positiva (`1`) nos cinco folds.
- **Desempate:** média do F1-score ponderado na validação cruzada.
- **Métricas complementares:** acurácia, precisão ponderada, F1 ponderado e ROC AUC; também são exibidas no teste holdout.
- **Reprodutibilidade:** a divisão treino/teste usa `random_state=42`; o `StratifiedKFold` também embaralha os dados com `random_state=42`.
- **Escalonamento:** o notebook compara versões escalonadas e não escalonadas. No relatório de CV, o pipeline aplica imputação pela média e, quando indicado, `RobustScaler`, seguido do estimador.

O ranking é uma ordenação experimental sobre esta divisão e estes parâmetros. Ele não demonstra desempenho em dados externos nem constitui validação clínica.

## Ranking registrado

As métricas de teste abaixo vêm do holdout de 171 observações. “Recall CV” é a média e o desvio padrão entre cinco folds e é a métrica que determina a ordem, com F1 CV como desempate.

| Rank | Modelo | Acurácia teste | Recall teste | F1 teste | AUC teste | Recall CV (média ± DP) | F1 CV (média ± DP) |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Regressão logística escalonada | 0,977 | 0,938 | 0,976 | 0,998 | 0,953 ± 0,019 | 0,980 ± 0,011 |
| 2 | SVM escalonado | 0,965 | 0,906 | 0,965 | 0,998 | 0,939 ± 0,045 | 0,967 ± 0,022 |
| 3 | LightGBM escalonado | 0,965 | 0,906 | 0,965 | 0,999 | 0,918 ± 0,058 | 0,952 ± 0,033 |
| 4 | XGBoost | 0,965 | 0,906 | 0,965 | 0,996 | 0,918 ± 0,058 | 0,949 ± 0,029 |
| 5 | XGBoost escalonado | 0,965 | 0,906 | 0,965 | 0,996 | 0,918 ± 0,058 | 0,949 ± 0,029 |
| 6 | LightGBM | 0,965 | 0,906 | 0,965 | 0,999 | 0,918 ± 0,058 | 0,944 ± 0,034 |
| 7 | CatBoost | 0,971 | 0,922 | 0,970 | 0,999 | 0,918 ± 0,076 | 0,957 ± 0,037 |
| 8 | CatBoost escalonado | 0,971 | 0,922 | 0,970 | 0,999 | 0,918 ± 0,076 | 0,957 ± 0,037 |
| 9 | Random Forest | 0,971 | 0,922 | 0,970 | 0,997 | 0,911 ± 0,072 | 0,944 ± 0,041 |
| 10 | Random Forest escalonada | 0,971 | 0,922 | 0,970 | 0,997 | 0,911 ± 0,072 | 0,944 ± 0,041 |
| 11 | Naive Bayes | 0,936 | 0,844 | 0,935 | 0,996 | 0,905 ± 0,067 | 0,939 ± 0,039 |
| 12 | Naive Bayes escalonado | 0,936 | 0,875 | 0,935 | 0,993 | 0,898 ± 0,065 | 0,929 ± 0,045 |
| 13 | KNN escalonado | 0,947 | 0,875 | 0,947 | 0,997 | 0,898 ± 0,070 | 0,956 ± 0,033 |
| 14 | Árvore de decisão | 0,906 | 0,781 | 0,904 | 0,922 | 0,857 ± 0,083 | 0,916 ± 0,035 |
| 15 | Árvore de decisão escalonada | 0,906 | 0,781 | 0,904 | 0,922 | 0,857 ± 0,083 | 0,916 ± 0,035 |
| 16 | KNN | 0,936 | 0,844 | 0,935 | 0,984 | 0,830 ± 0,112 | 0,915 ± 0,046 |
| 17 | SVM | 0,901 | 0,734 | 0,897 | 0,984 | 0,776 ± 0,095 | 0,899 ± 0,038 |

## Leitura dos resultados

- A regressão logística escalonada ficou em primeiro lugar, com recall CV de `0,953 ± 0,019`, acurácia de teste de `0,977` e recall de teste de `0,938` para a classe `1`.
- O SVM escalonado ficou em segundo lugar. A diferença de recall CV em relação à regressão logística é de 0,014 nesta execução.
- O SVM sem escalonamento teve o menor recall de teste entre as linhas do ranking (`0,734`); o escalonamento elevou esse resultado para `0,906`.
- O escalonamento não mudou os números apresentados para árvore de decisão, Random Forest, XGBoost e CatBoost neste teste. Isso não prova que o escalonamento seja dispensável em outras divisões ou configurações.
- AUC de teste alta não equivale a recall alto no limiar de classificação utilizado. Por exemplo, o SVM sem escalonamento registrou AUC `0,984` e recall `0,734`.

## Pipelines e parâmetros

### Preparação e partição

O notebook usa os objetos serializados pelo pré-processamento. A partição é estratificada e mantém 30% para teste. O conjunto de treino é usado tanto para ajustar os modelos quanto para a validação cruzada; o holdout é reportado separadamente.

### Validação cruzada

Para cada estimador, `make_comparative_report_md` constrói um `sklearn.pipeline.Pipeline` nesta ordem:

```text
SimpleImputer(strategy="mean")
RobustScaler()  # somente nas variantes marcadas para escalonamento
estimador
```

O pipeline é avaliado com `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`. As métricas usadas no relatório são acurácia, precisão ponderada, recall binário da classe `1`, F1 ponderado e ROC AUC. A tabela apresenta média e desvio padrão amostral (`ddof=1`).

### Principais configurações documentadas no notebook

| Algoritmo | Configuração explícita |
| :--- | :--- |
| Naive Bayes | `GaussianNB()` |
| SVM | `SVC(kernel="rbf", C=1, random_state=42)` |
| Regressão logística | `C=1.0`, `max_iter=500`, `random_state=42`; solver `lbfgs` na variante escalonada |
| KNN | `n_neighbors=15`, distância Minkowski, `p=2` |
| Árvore de decisão | `criterion="gini"`, `max_depth=5`, `min_samples_split=3`, `min_samples_leaf=1`, `random_state=42` |
| Random Forest | `n_estimators=150`, `criterion="entropy"`, `max_depth=5`, `random_state=42` |
| XGBoost | `max_depth=2`, `learning_rate=0.05`, `n_estimators=250`, `objective="binary:logistic"`, `random_state=42` |
| LightGBM | `num_leaves=250`, `objective="binary"`, `max_depth=2`, `learning_rate=0.05`, `max_bin=100`, `min_child_samples=10`, `verbosity=-1` |
| CatBoost | `iterations=120`, `eval_metric="Accuracy"`, `loss_function="Logloss"`, `random_state=42`, `verbose=0` |

## Limitações observadas

- A regressão logística sem escalonamento não convergiu em 500 iterações no output salvo. A variante escalonada convergiu e foi a primeira no ranking.
- O output salvo registra avisos de depreciação do parâmetro `C` na versão de scikit-learn usada naquele ambiente. As versões declaradas em `requirements.txt` podem mudar esse comportamento.
- O ranking e os resultados dependem da partição, dos parâmetros e dos outputs atualmente salvos no notebook. A documentação não executou novamente o pipeline.
- Estes resultados são acadêmicos e não validam um sistema de apoio a decisão médica.

## Fonte

Resultados, parâmetros e lógica de comparação: [`notebooks/models.ipynb`](../../notebooks/models.ipynb). Preparação dos dados: [`notebooks/preprocessed.ipynb`](../../notebooks/preprocessed.ipynb). Funções de avaliação: [`src/functions.py`](../../src/functions.py).
