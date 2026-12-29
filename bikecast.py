from pathlib import Path
import argparse
import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

FEATURES = ["lag_1h", "lag_24h", "hour", "weekday"]
TRAIN_END = pd.Timestamp("2018-07-31 23:00:00")
VALID_START = pd.Timestamp("2018-08-01 00:00:00")
VALID_END = pd.Timestamp("2018-09-30 23:00:00")
TEST_START = pd.Timestamp("2018-10-01 00:00:00")
TEST_END = pd.Timestamp("2018-11-30 23:00:00")

CANDIDATES = {
    "random_forest": RandomForestRegressor(
        n_estimators=250, max_depth=14, min_samples_leaf=2,
        random_state=42, n_jobs=-1
    ),
    "hist_gradient_boosting": HistGradientBoostingRegressor(
        max_iter=250, learning_rate=0.08, max_leaf_nodes=20,
        l2_regularization=1.0, random_state=42
    ),
}


def load_history(csv_path):
    df = pd.read_csv(csv_path, usecols=["date", "hour", "rental_count"])
    df["datetime"] = pd.to_datetime(df["date"]) + pd.to_timedelta(df["hour"], unit="h")
    df = df.sort_values("datetime").reset_index(drop=True)

    if df["datetime"].duplicated().any():
        raise ValueError("O CSV contém horários repetidos.")
    if not df["datetime"].diff().dropna().eq(pd.Timedelta(hours=1)).all():
        raise ValueError("O CSV deve conter uma sequência horária sem lacunas.")
    if (df["rental_count"] < 0).any():
        raise ValueError("rental_count não pode ser negativo.")

    return df


def build_examples(df):
    data = df.copy()
    data["lag_1h"] = data["rental_count"].shift(1)
    data["lag_24h"] = data["rental_count"].shift(24)
    data["hour"] = data["datetime"].dt.hour
    data["weekday"] = data["datetime"].dt.weekday
    return data.dropna(subset=["lag_1h", "lag_24h"]).reset_index(drop=True)


def split_examples(examples):
    train = examples[examples["datetime"] <= TRAIN_END]
    valid = examples[examples["datetime"].between(VALID_START, VALID_END)]
    test = examples[examples["datetime"].between(TEST_START, TEST_END)]
    return train, valid, test


def metrics(actual, predicted):
    return {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
    }


def fit_and_evaluate(csv_path):
    df = load_history(csv_path)
    examples = build_examples(df)
    train, valid, test = split_examples(examples)

    if (len(train), len(valid), len(test)) != (5808, 1464, 1464):
        raise ValueError(
            "A divisão esperada não foi encontrada. Verifique se o CSV contém "
            "o ano completo de 01/12/2017 a 30/11/2018."
        )

    X_train, y_train = train[FEATURES], train["rental_count"]
    X_valid, y_valid = valid[FEATURES], valid["rental_count"]

    fitted = {}
    validation_results = {}

    for name, model in CANDIDATES.items():
        model.fit(X_train, y_train)
        fitted[name] = model
        prediction = model.predict(X_valid)
        validation_results[name] = metrics(y_valid, prediction)

    validation_results["referencia_lag_1h"] = metrics(
        y_valid, valid["lag_1h"]
    )
    validation_results["referencia_lag_24h"] = metrics(
        y_valid, valid["lag_24h"]
    )

    selected_name = min(
        CANDIDATES,
        key=lambda name: validation_results[name]["MAE"]
    )
    selected_model = fitted[selected_name]

    X_test, y_test = test[FEATURES], test["rental_count"]
    test_results = {
        selected_name: metrics(y_test, selected_model.predict(X_test)),
        "referencia_lag_1h": metrics(y_test, test["lag_1h"]),
        "referencia_lag_24h": metrics(y_test, test["lag_24h"]),
    }

    return {
        "selected_name": selected_name,
        "model": selected_model,
        "validation": validation_results,
        "test": test_results,
        "test_data": test,
    }


def print_results(results):
    print(f"Modelo escolhido pela validação: {results['selected_name']}")
    print("\nValidação")
    print(pd.DataFrame(results["validation"]).T.round(2).to_string())
    print("\nTeste final")
    print(pd.DataFrame(results["test"]).T.round(2).to_string())


def predict(csv_path, results):
    history = load_history(csv_path)
    if len(history) < 24:
        raise ValueError("Informe pelo menos 24 horas consecutivas.")

    last = history.iloc[-1]
    next_time = last["datetime"] + pd.Timedelta(hours=1)
    row = pd.DataFrame([{
        "lag_1h": int(last["rental_count"]),
        "lag_24h": int(history.iloc[-24]["rental_count"]),
        "hour": next_time.hour,
        "weekday": next_time.weekday(),
    }])
    estimate = max(0, int(round(results["model"].predict(row[FEATURES])[0])))

    print(f"Última hora do histórico: {last['datetime']:%Y-%m-%d, %Hh}")
    print(f"Hora prevista:            {next_time:%Y-%m-%d, %Hh}")
    print(f"Estimativa:               {estimate} locações")


def plot_test(results, start, end, output):
    test = results["test_data"].copy()
    start_time = pd.Timestamp(start)
    end_time = pd.Timestamp(end)
    section = test[test["datetime"].between(start_time, end_time)]

    if section.empty:
        raise ValueError("Não há dados de teste nesse intervalo.")

    prediction = results["model"].predict(section[FEATURES])
    plt.figure(figsize=(12, 5))
    plt.plot(section["datetime"], section["rental_count"],
             label="Locações observadas", linewidth=1.8)
    plt.plot(section["datetime"], prediction,
             label="Previsão do BikeCast", linewidth=1.5)
    plt.xlabel("Horário")
    plt.ylabel("Quantidade de locações")
    plt.title(f"BikeCast — {start_time:%d/%m/%Y} a {end_time:%d/%m/%Y}")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output, dpi=160)
    print(f"Gráfico salvo em: {output}")


def main():
    parser = argparse.ArgumentParser(description="Previsão horária de locações de bicicletas.")
    parser.add_argument("comando", choices=["avaliar", "prever", "grafico"])
    parser.add_argument("--dados", default="bike_hours.csv")
    parser.add_argument("--historico", help="CSV com as últimas horas encerradas.")
    parser.add_argument("--inicio", default="2018-10-01")
    parser.add_argument("--fim", default="2018-10-07")
    parser.add_argument("--saida", default="bikecast_teste.png")
    args = parser.parse_args()

    results = fit_and_evaluate(args.dados)

    if args.comando == "avaliar":
        print_results(results)
    elif args.comando == "prever":
        predict(args.historico or args.dados, results)
    else:
        plot_test(results, args.inicio, args.fim, args.saida)


if __name__ == "__main__":
    main()
