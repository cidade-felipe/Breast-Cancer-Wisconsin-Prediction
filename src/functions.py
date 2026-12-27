import numpy as np
import plotly.express as px
from IPython.display import Markdown, display
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
   accuracy_score,
   classification_report,
   confusion_matrix,
   f1_score,
   make_scorer,
   precision_score,
   recall_score,
   roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler


def make_confunsion_matrix(model : str, y_test, y_pred, height=600, width=1200, color_right='green', color_wrong='red'):
   classes = [0,1]
   nomes = [str(c) for c in classes]
   cm = confusion_matrix(y_test, y_pred, labels=classes)
   # 1 na diagonal (acerto), 0 fora dela (erro)
   cores = np.eye(len(nomes), dtype=int)

   fig = px.imshow(
      cores,
      x=nomes,
      y=nomes,
      height=height,
      width=width,
      color_continuous_scale=[color_wrong, color_right],  # vermelho, verde
      range_color=[0, 1],
      labels={"x": "Classe prevista", "y": "Classe real"},
      title=f"Matriz de confusão do {model} - {color_right}: acertos | {color_wrong}: erros",
   )

   tooltip = [
      [
         f"Real: {real}<br>Prevista: {prevista}<br>Quantidade: {cm[i, j]}"
         for j, prevista in enumerate(nomes)
      ]
      for i, real in enumerate(nomes)
   ]

   fig.update_traces(
      text=cm,
      texttemplate="%{text}",
      textfont_size=18,       # tamanho dos números nas células
      hovertext=tooltip,
      hoverinfo="text",
      hovertemplate=None,     # remove o template anterior
   )

   fig.update_coloraxes(showscale=False)
   fig.update_layout(title_font_size=18)                 # título do gráfico
   fig.update_xaxes(title_font_size=14, tickfont_size=14) # rótulo do eixo X e classes 0/1
   fig.update_yaxes(title_font_size=14, tickfont_size=14) # rótulo do eixo Y e classes 0/1
   fig.update_traces(hoverlabel_font_size=14)             # texto ao passar o mouse
   return fig


def make_classification_report_md(model: str, y_test, y_pred, y_score) -> str:
   report = classification_report(
      y_test, y_pred, output_dict=True, zero_division=0
   )

   total = len(y_test)
   acertos = int(accuracy_score(y_test, y_pred, normalize=False))
   erros = total - acertos
   accuracy = acertos / total

   if len(set(y_test)) == 1:
      auc_md = "Indefinida (apenas uma classe no conjunto de teste)"
   else:
      auc_md = f"{roc_auc_score(y_test, y_score):.3f}"

   nomes = {
      "macro avg": "Média macro",
      "weighted avg": "Média ponderada",
   }

   linhas = [
      f"## Relatório de classificação — {model}",
      "",
      f"#### Acurácia: {accuracy:.2%}",
      "",
      f"- ROC AUC: {auc_md}",
      f"- Acertos: {acertos} de {total}",
      f"- Erros: {erros} de {total}",
      "",
      "| Classe | Precisão | Recall | F1-score | Suporte |",
      "| :--- | ---: | ---: | ---: | ---: |",
   ]

   for classe, metricas in report.items():
      if classe == "accuracy":
         continue

      nome = nomes.get(classe, classe)
      linhas.append(
         f"| {nome} | {metricas['precision']:.3f} "
         f"| {metricas['recall']:.3f} | {metricas['f1-score']:.3f} "
         f"| {metricas['support']:.0f} |"
      )
   report = "\n".join(linhas)
   return display(Markdown(report))




def make_comparative_report_md(
   y_real,
   resultados,
   features_cv,
   target_cv,
   classe_positiva=1,
   top_n=5,
   n_splits=5,
   random_state=42,
):
   """Compara as previsões de teste e calcula validação cruzada estratificada.

   Cada modelo em resultados deve informar y_pred, y_score, estimador e
   escalonar. features_cv e target_cv devem ser os dados de treino originais,
   antes de qualquer imputação ou escalonamento.
   """
   if top_n is not None and top_n < 1:
      raise ValueError("top_n precisa ser pelo menos 1 ou None.")
   if n_splits < 2:
      raise ValueError("n_splits precisa ser pelo menos 2.")

   cv = StratifiedKFold(
      n_splits=n_splits,
      shuffle=True,
      random_state=random_state,
   )
   metricas_cv = {
      "acuracia": "accuracy",
      "precisao": "precision_weighted",
      "recall": make_scorer(
         recall_score,
         pos_label=classe_positiva,
         zero_division=0,
      ),
      "f1": "f1_weighted",
      "auc": "roc_auc",
   }
   linhas = []

   for nome, resultado in resultados.items():
      estimador = resultado.get("estimador")
      if estimador is None:
         raise ValueError(
            f"O resultado de {nome} precisa incluir 'estimador'."
         )

      etapas = [("imputador", SimpleImputer(strategy="mean"))]
      if resultado.get("escalonar", False):
         etapas.append(("scaler", RobustScaler()))
      etapas.append(("modelo", estimador))
      pipeline = Pipeline(etapas)

      scores_cv = cross_validate(
         pipeline,
         features_cv,
         target_cv,
         scoring=metricas_cv,
         cv=cv,
         n_jobs=1,
         error_score="raise",
      )

      metricas_media_dp = {}
      for metrica in metricas_cv:
         valores = scores_cv[f"test_{metrica}"]
         metricas_media_dp[metrica] = (
            valores.mean(),
            valores.std(ddof=1),
         )

      y_pred = resultado["y_pred"]
      y_score = resultado.get("y_score")
      auc_teste = None
      if y_score is not None and len(set(y_real)) == 2:
         auc_teste = roc_auc_score(y_real, y_score)

      linhas.append({
         "modelo": nome,
         "acuracia_teste": accuracy_score(y_real, y_pred),
         "precisao_teste": precision_score(
            y_real, y_pred, average="weighted", zero_division=0
         ),
         "recall_teste": recall_score(
            y_real,
            y_pred,
            pos_label=classe_positiva,
            average="binary",
            zero_division=0,
         ),
         "f1_teste": f1_score(
            y_real, y_pred, average="weighted", zero_division=0
         ),
         "auc_teste": auc_teste,
         "cv": metricas_media_dp,
      })

   linhas.sort(
      key=lambda linha: (
         linha["cv"]["recall"][0],
         linha["cv"]["f1"][0],
      ),
      reverse=True,
   )
   if top_n is not None:
      linhas = linhas[:top_n]

   tabela = [
      "| Rank | Algoritmo | Acurácia teste | Precisão teste | Recall teste | F1 teste | AUC teste | Acurácia CV (média ± DP) | Precisão CV (média ± DP) | Recall CV (média ± DP) | F1 CV (média ± DP) | AUC CV (média ± DP) |",
      "| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
   ]

   for posicao, linha in enumerate(linhas, start=1):
      cv_texto = {
         metrica: f"{media:.3f} ± {desvio:.3f}"
         for metrica, (media, desvio) in linha["cv"].items()
      }
      auc_teste = (
         f"{linha['auc_teste']:.3f}"
         if linha["auc_teste"] is not None
         else "—"
      )
      tabela.append(
         f"| {posicao} | {linha['modelo']} "
         f"| {linha['acuracia_teste']:.3f} "
         f"| {linha['precisao_teste']:.3f} "
         f"| {linha['recall_teste']:.3f} "
         f"| {linha['f1_teste']:.3f} "
         f"| {auc_teste} "
         f"| {cv_texto['acuracia']} "
         f"| {cv_texto['precisao']} "
         f"| {cv_texto['recall']} "
         f"| {cv_texto['f1']} "
         f"| {cv_texto['auc']} |"
      )

   quantidade = f"Top {top_n}" if top_n is not None else "Todos os modelos"
   report = (
      f"## Comparação dos modelos ({quantidade})\n\n"
      f"Ranking ordenado pela média do recall da classe **{classe_positiva}** "
      f"na validação cruzada estratificada de {n_splits} folds; "
      "desempate pela média do F1-score ponderado. As métricas de teste "
      "vêm da partição holdout. Valores de CV estão em média ± desvio padrão.\n\n"
      + "\n".join(tabela)
   )
   return display(Markdown(report))
