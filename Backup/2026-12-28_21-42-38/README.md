# Breast Cancer Wisconsin Prediction

Projeto de estudo de ciência de dados e aprendizado de máquina para preparar os dados do Breast Cancer Wisconsin Diagnostic e comparar classificadores que distinguem diagnósticos benignos e malignos.

## Visão geral

O trabalho é organizado em notebooks. O fluxo principal baixa o conjunto de dados do Kaggle, transforma as colunas e o diagnóstico, gera arquivos processados e objetos `pickle` para atributos e alvo. Em seguida, o notebook de modelos divide os dados em treino e teste, avalia diferentes algoritmos e apresenta métricas e visualizações.

Este repositório é voltado a estudo e experimentação. Os resultados não devem ser usados para orientar diagnóstico ou tratamento médico.

## O que está incluído

- Pré-processamento do dataset, incluindo remoção de coluna auxiliar, tradução de nomes de atributos e codificação do diagnóstico (`M` como `1`, `B` como `0`).
- Análises exploratórias de valores ausentes, duplicatas e distribuições.
- Comparação de Naive Bayes, SVM, regressão logística, KNN, árvore de decisão, Random Forest, XGBoost, LightGBM e CatBoost.
- Avaliação com matriz de confusão, acurácia, precisão, recall, F1-score e ROC AUC.
- Comparação com validação cruzada estratificada no conjunto de treino.
- Funções compartilhadas para gerar matrizes de confusão e relatórios em Markdown.

## Tecnologias

- Python e Jupyter Notebook
- pandas, NumPy e scikit-learn
- Plotly
- XGBoost, LightGBM e CatBoost
- KaggleHub para baixar o dataset
- `pickle` para armazenar atributos e alvo intermediários

As dependências Python declaradas estão em [`requirements.txt`](requirements.txt).

## Requisitos

- Python instalado.
- Acesso à internet na etapa de download via KaggleHub.
- Jupyter Notebook ou JupyterLab para executar os notebooks.

O arquivo de dependências lista as bibliotecas do projeto, mas não fixa uma versão mínima do Python nem inclui `notebook` ou `jupyterlab`. Instale uma dessas ferramentas separadamente caso ainda não esteja disponível.

## Instalação

Na raiz do repositório, crie e ative um ambiente virtual. No Windows PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install notebook
```

No macOS ou Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install notebook
```

## Como executar

Abra o Jupyter na raiz do repositório:

```bash
jupyter notebook
```

1. Execute `notebooks/preprocessed.ipynb` para baixar e preparar o dataset e gerar `data/pickle/features/features.pkl` e `data/pickle/target/target.pkl`.
2. Execute `notebooks/models.ipynb` para treinar e comparar os classificadores. O notebook espera os dois arquivos `pickle` gerados na etapa anterior.
3. `notebooks/eda.ipynb` contém células exploratórias, mas atualmente aponta para `data/processed/saude_maternal_risco_gestacao.csv`, arquivo que não corresponde ao dataset deste projeto. Essa etapa não está pronta para execução neste repositório.

Os notebooks usam caminhos relativos à pasta `notebooks`; por isso, mantenha a estrutura de diretórios do projeto e abra-os pelo Jupyter iniciado na raiz.

## Dados e pré-processamento

O notebook de preparação baixa pelo KaggleHub o dataset [Breast Cancer Wisconsin (Diagnostic)](https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data). O arquivo de origem é esperado como `data.csv` e é copiado para `data/raw/`. A versão processada é gravada em `data/processed/breast_cancer_wisconsin.csv`.

O diagnóstico é codificado como `1` para maligno e `0` para benigno. Para os arquivos `pickle` usados no treinamento, o notebook remove a coluna de identificador e separa os atributos (`features`) do alvo (`target`). A divisão usada no notebook de modelos reserva 30% para teste, com estratificação e `random_state=42`.

## Estrutura do repositório

```text
.
├── data/
│   ├── raw/                 # Dataset original
│   ├── processed/           # CSV após o pré-processamento
│   └── pickle/              # Atributos e alvo serializados
├── figures/                 # Imagens de apoio aos notebooks
├── notebooks/
│   ├── preprocessed.ipynb   # Download e preparação dos dados
│   ├── eda.ipynb            # Análises exploratórias
│   └── models.ipynb         # Treino e avaliação de classificadores
├── src/
│   └── functions.py         # Funções de visualização e relatórios
├── requirements.txt
├── LICENSE
└── README.md
```

## Módulo de apoio

`src/functions.py` reúne funções para montar matrizes de confusão, relatórios de classificação e comparação de modelos com validação cruzada estratificada. O notebook de modelos importa esse módulo; mantenha a pasta `src` acessível no caminho de importação ao abrir o notebook.

## Licença

Este projeto está sob a licença MIT. Consulte [`LICENSE`](LICENSE) para o texto completo.
