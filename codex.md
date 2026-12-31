# Contexto técnico

- Projeto de estudo para pré-processar o dataset Breast Cancer Wisconsin Diagnostic e comparar classificadores binários.
- `notebooks/preprocessed.ipynb` baixa dados via KaggleHub e cria CSV processado e objetos `pickle` de atributos e alvo em `data/`.
- `notebooks/models.ipynb` treina classificadores, compara versões escalonadas e calcula métricas de teste e validação cruzada. `src/functions.py` contém funções de relatório e visualização usadas pelo notebook.
- `notebooks/eda.ipynb` atualmente lê `data/processed/saude_maternal_risco_gestacao.csv`, que não pertence ao fluxo deste dataset.
- As dependências Python ficam em `requirements.txt`. Para abrir os notebooks, o README documenta `jupyter notebook` a partir da raiz.
- Ao alterar arquivos existentes, criar cópia em `Backup/` com data e hora, preservando a estrutura. Não versionar ambientes virtuais nem artefatos temporários.
