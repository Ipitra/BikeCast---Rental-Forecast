# 🚲 BikeCast (`bikecast`)

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=for-the-badge&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Interface](https://img.shields.io/badge/Interface-CLI%20%2F%20Terminal-4D4D4D?style=for-the-badge)
![Dados](https://img.shields.io/badge/Dados-CC%20BY%204.0-brightgreen?style=for-the-badge)

Ferramenta de linha de comando em **Python** que estima a quantidade de bicicletas alugadas na próxima hora em Seul. O BikeCast utiliza o histórico de locações e informações de calendário para prever a próxima hora usando apenas dados que já estão disponíveis no momento da consulta.

---

## 🎯 Contexto do Problema

Ao terminar uma hora, a quantidade de bicicletas alugadas naquele intervalo já é conhecida. Com essa informação e a quantidade registrada na mesma hora do dia anterior, o BikeCast estima quantas locações podem acontecer na hora seguinte.

Por exemplo, uma consulta feita à meia-noite pode usar os registros até 23h do dia anterior para prever o intervalo entre 00h e 01h. A contagem real dessa hora ainda não é conhecida no momento da previsão.

---

## 🚀 Principais Funcionalidades

* **Entradas do modelo:** `lag_1h`, `lag_24h`, `hour` e `weekday`, calculadas para a hora que será prevista.
* **Preparação do histórico:** ordenação por data e hora, mantendo todas as horas consecutivas, inclusive períodos sem operação e com zero locações.
* **Comparação de candidatos (`bikecast.py`):** Random Forest e HistGradientBoostingRegressor, comparados com as referências `lag_1h` e `lag_24h`.
* **Divisão temporal:** 5.808 exemplos para treino, 1.464 para validação e 1.464 para teste. As primeiras 24 horas são usadas somente para formar o histórico inicial.
* **Escolha do modelo:** o candidato com menor MAE na validação é selecionado. O teste final é usado somente para avaliar o modelo escolhido.
* **Consulta (`prever`):** recebe um CSV com pelo menos 24 horas consecutivas encerradas e estima a hora seguinte.
* **Gráfico (`grafico`):** compara as locações observadas com as previsões do modelo escolhido em um intervalo do teste.
* **Métricas:** MAE e RMSE calculados para os candidatos e referências nos mesmos horários.

Os modelos são ajustados somente com o período de treino. Na validação e no teste, os lags são formados com as contagens reais das horas anteriores, sem reajustar o modelo.

---

## 📂 Estrutura do Repositório

* `bikecast.py` — leitura e preparação do histórico, treinamento, comparação, consulta e geração do gráfico
* `requirements.txt` — dependências externas e versões (`pandas==2.2.3`, `numpy==2.2.1`, `scikit-learn==1.6.1`, `matplotlib==3.10.0`, `joblib==1.4.2`)
* `recorte_exemplo.csv` — exemplo com 24 horas para testar a consulta
* `bike_hours.csv` — arquivo de dados preparado esperado pela ferramenta, colocado na raiz do repositório

---

## ⚙️ Instalação

Requer Python 3.10 ou superior.

```bash
python -m venv .venv
```

Ative o ambiente virtual:

```bash
# Linux / macOS
source .venv/bin/activate

# Windows
.venv\Scripts\activate
```

Instale as dependências:

```bash
pip install -r requirements.txt
```

Baixe o arquivo preparado e coloque `bike_hours.csv` na raiz do repositório.

---

## 📥 Dados

A ferramenta utiliza o arquivo preparado `bike_hours.csv`, derivado do conjunto **Seoul Bike Sharing Demand** (UCI Machine Learning Repository), com registros horários de 01/12/2017 a 30/11/2018 e as colunas `date`, `hour` e `rental_count`.

* **Download (`bike_hours.csv`):** https://api.neps.academy/files/197
* **Conjunto original de referência (UCI):** https://archive.ics.uci.edu/dataset/560/seoul+bike+sharing+demand
* **Licença:** [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)

> ⚠️ **Atenção:** O arquivo bruto original da UCI não pode ser usado diretamente com as colunas exigidas pelo programa (`date`, `hour` e `rental_count`). Utilize o arquivo preparado disponível em `https://api.neps.academy/files/197` salvo como `bike_hours.csv`.

---

## 🔎 Primeira Consulta

A consulta deve receber pelo menos 24 horas consecutivas já encerradas. O CSV precisa conter as colunas `date`, `hour` e `rental_count`.

O arquivo `recorte_exemplo.csv` já contém 24 horas consecutivas, terminando às 23h de 07/10/2018. Para fazer uma previsão da hora seguinte, execute:

```bash
python bikecast.py prever --dados bike_hours.csv --historico recorte_exemplo.csv
```

O programa treina os dois candidatos com o período de treino, escolhe o modelo pelo MAE de validação e apresenta:

* a última hora do histórico;
* a hora prevista;
* a estimativa de locações.

Para usar outro recorte, substitua `recorte_exemplo.csv` pelo caminho do seu arquivo.

---

## 📊 Comparação dos Modelos

Para executar a avaliação completa:

```bash
python bikecast.py avaliar --dados bike_hours.csv
```

Os candidatos configurados no código são:

* **RandomForestRegressor:** 250 árvores, profundidade máxima 14, mínimo de 2 amostras por folha e `random_state=42`.
* **HistGradientBoostingRegressor:** 250 iterações, taxa de aprendizado 0,08, máximo de 20 folhas e `random_state=42`.

A divisão dos exemplos considera a hora-alvo:

| Parte | Período | Exemplos |
|---|---|---:|
| Treino | 02/12/2017 a 31/07/2018 | 5.808 |
| Validação | 01/08/2018 a 30/09/2018 | 1.464 |
| Teste | 01/10/2018 a 30/11/2018 | 1.464 |

Na validação, são apresentados MAE e RMSE dos dois candidatos e das duas referências. O candidato com menor MAE é escolhido. No teste final, são comparados somente esse candidato e as duas referências.

---

## 📈 Gerar Gráfico

O gráfico compara as locações reais com as previsões do modelo escolhido no intervalo informado.

```bash
python bikecast.py grafico --dados bike_hours.csv --inicio 2018-10-01 --fim 2018-10-07 --saida bikecast_teste.png
```

* Eixo X: horário.
* Eixo Y: quantidade de locações.

O intervalo deve pertencer ao período de teste, entre 01/10/2018 e 30/11/2018.

---

## 🧠 Observações

As primeiras 24 horas do arquivo não são usadas como exemplos de treino, pois ainda não existe histórico suficiente para calcular `lag_24h`.

As métricas descrevem somente os períodos avaliados. Um registro com zero locações indica que não houve locações naquela hora; não representa uma estimativa da demanda caso o serviço estivesse em operação.
