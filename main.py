import os
import json
from datetime import datetime, timezone

import requests
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


BASE_URL = "https://e6uw49pbah.execute-api.us-east-1.amazonaws.com/dev"
TOKEN = "STUDENT_TOKEN_2026"
headers = {
    "Authorization": f"Bearer {TOKEN}"
}

# directory pod zapis danych przed i po przeróbce
DATA_DIR = "data"
RAW_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
REPORTS_DIR = os.path.join(DATA_DIR, "reports")

for _dir in (RAW_DIR, PROCESSED_DIR, REPORTS_DIR):
    os.makedirs(_dir, exist_ok=True)


def extract_records(payload):
    # lista pomiarów z tego, co oddaje API
    # instance = list
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
    # instance = dict
        for key in ("records", "data", "items", "results", "measurements"):
            if key in payload and isinstance(payload[key], list):
                return payload[key]
            # dict na list
    raise ValueError(
        f"value error"
        f"{list(payload.keys()) if isinstance(payload, dict) else type(payload)}"
    )


def fetch_weather_data(station_id="GDN_01", limit=100):
    # pobranie danych ze stacji
    url = f"{BASE_URL}/weather/batch?station_id={station_id}&limit={limit}"
    try:
        response = requests.get(url, headers=headers)
        if response.status_code == 200:
            print(f"pomyślnie pobrano dane z {station_id}.")
            records = extract_records(response.json())
            return pd.DataFrame(records)
        else:
            print(f"Error: ({response.status_code}): {response.text}")
            return None
    except Exception as e:
        print(f"connection error: {e}")
        return None


def persist_raw_data(df, station_id):
    # pobiera dane surowe do pliku
    run_ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    filename = f"weather_raw_{station_id}_{run_ts}.csv"
    filepath = os.path.join(RAW_DIR, filename)
    df.to_csv(filepath, index=False)

    metadata = {
        "file": filename,
        "station_id": station_id,
        "rows": len(df),
        "columns": list(df.columns),
        "fetched_at_utc": run_ts,
    }
    meta_path = os.path.join(RAW_DIR, f"weather_raw_{station_id}_{run_ts}.meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print(f"Surowe dane zapisane w: {filepath} ({len(df)} wierszy")
    return filepath


df_raw = fetch_weather_data(station_id="GDN_01", limit=150)
data_source = "api"

raw_filepath = persist_raw_data(df_raw, station_id="GDN_01")


# Inżynieria cech
def build_feature_table(df):
    # Przekształcenie danych z API do tabel dla modelu
    df_features = df.copy()

    # Normalizacja czasu
    df_features['timestamp'] = pd.to_datetime(df_features['timestamp'])
    df_features = df_features.sort_values(by=['station_id', 'timestamp']).reset_index(drop=True)

    # Cechy czasowe
    df_features['hour_of_day'] = df_features['timestamp'].dt.hour
    df_features['day_of_week'] = df_features['timestamp'].dt.dayofweek

    # Przekształcenie kierunku wiatru
    if pd.api.types.is_numeric_dtype(df_features['wind_direction']):
        radians = np.deg2rad(df_features['wind_direction'].astype(float))
        df_features['wind_direction_sin'] = np.sin(radians)
        df_features['wind_direction_cos'] = np.cos(radians)
        df_features = df_features.drop(columns=['wind_direction'])

    # Cechy opóźnione (Lag features)
    for lag in [1, 2, 3]:
        df_features[f'temp_lag_{lag}h'] = df_features.groupby('station_id')['temperature'].shift(lag)
        df_features[f'humidity_lag_{lag}h'] = df_features.groupby('station_id')['humidity'].shift(lag)
        df_features[f'wind_lag_{lag}h'] = df_features.groupby('station_id')['wind_speed'].shift(lag)
        if 'pressure' in df_features.columns:
            df_features[f'pressure_lag_{lag}h'] = df_features.groupby('station_id')['pressure'].shift(lag)

    # Cechy kroczące (Rolling features)
    # Średnia temp
    df_features['temp_rolling_mean_6h'] = df_features.groupby('station_id')['temperature'] \
        .transform(lambda x: x.shift(1).rolling(window=6).mean())
    # Maksymalny opad z ostatnich 12 godzin
    df_features['rain_rolling_max_12h'] = df_features.groupby('station_id')['rain_mm'] \
        .transform(lambda x: x.shift(1).rolling(window=12).max())
    # Trend ciśnienia z ostatnich 3 godzin
    if 'pressure' in df_features.columns:
        df_features['pressure_delta_3h'] = df_features.groupby('station_id')['pressure'] \
            .transform(lambda x: x.shift(1) - x.shift(4))

    # Usunięcie NAN
    df_features = df_features.dropna().reset_index(drop=True)
    return df_features


def run_feature_quality_checks(df_features):
    # Podstawowe kontrole cech
    issues = []

    # Sprawdzenie brakujących wartości
    null_counts = df_features.isnull().sum()
    cols_with_nulls = null_counts[null_counts > 0]
    if not cols_with_nulls.empty:
        issues.append(f"Wykryto NaN w: {cols_with_nulls.to_dict()}")

    # Usunięcie duplikatów timestamp dla tej samej stacji
    dup_count = df_features.duplicated(subset=['timestamp', 'station_id']).sum()
    if dup_count > 0:
        issues.append(f"Wykryto {dup_count} duplikatów.")

    # Zakresy wartości - powinne być fizycznie możliwe
    range_checks = {
        'humidity': (0, 100),
        'cloud_cover': (0, 100),
        'wind_speed': (0, 60),
        'rain_mm': (0, 300),
        'pressure': (900, 1050),
    }
    for col, (lo, hi) in range_checks.items():
        if col in df_features.columns:
            out_of_range = ((df_features[col] < lo) | (df_features[col] > hi)).sum()
            if out_of_range > 0:
                issues.append(f"Cecha '{col}': {out_of_range} wartości poza zakresem [{lo}, {hi}].")

    # Stałe cechy
    numeric_cols = df_features.select_dtypes(include=[np.number]).columns
    constant_cols = [c for c in numeric_cols if df_features[c].nunique(dropna=True) <= 1]
    if constant_cols:
        issues.append(f"Cechy o zerowej wariancji: {constant_cols}")

    # Spójność cech opóźnionych
    if 'temp_lag_1h' in df_features.columns:
        identical_share = (df_features['temp_lag_1h'] == df_features['temperature']).mean()
        if identical_share > 0.5:
            issues.append(
                f"Podejrzane cechy lag w: {identical_share:.0%} wierszy "
            )

    # Raport z jakości danych
    quality_report = {
        "checked_at_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "n_rows": len(df_features),
        "n_features": len(df_features.columns),
        "issues_found": len(issues),
        "issues": issues,
    }

    print("\nBłędy w zebranych danych:")
    if issues:
        for issue in issues:
            print(f" {issue}")
    else:
        print("Ni ma problemów")

    # Zapis do Jasona
    report_path = os.path.join(PROCESSED_DIR, "feature_quality_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(quality_report, f, indent=2, ensure_ascii=False)
    print(f"Raport jakości cech zapisany do: {report_path}")

    return quality_report


feature_table = build_feature_table(df_raw)

# Kontrola jakości wygenerowanych cech
quality_report = run_feature_quality_checks(feature_table)

# Zapis tabeli cech
processed_path = os.path.join(PROCESSED_DIR, "feature_table.csv")
feature_table.to_csv(processed_path, index=False)
print(f"Tabela cech zapisana do warstwy processed: {processed_path}")

# Modelowanie i ewaluacja ----------------------------------------------------------------------------------------------

# Przewidywanie temperatury
X = feature_table.drop(columns=['timestamp', 'station_id', 'temperature'])
y = feature_table['temperature']

# Podział chronologiczny
split_idx = int(len(feature_table) * 0.8)

X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Generowanie prognoz
predictions = model.predict(X_test)
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))


print(" Przetwarzanie danych zakończone")
print(f"Średni błąd bezwzględny (MAE): {mae:.2f} °C")
print(f"Pierwiastek błędu średniokwadratowego (RMSE): {rmse:.2f} °C")

# Słownik cech - feature dictionary
def build_feature_dictionary(feature_columns):

    descriptions = {
        'humidity': ('numeryczna', 'bazowa', 'Wilgotność powietrza w momencie pomiaru [%].'),
        'wind_speed': ('numeryczna', 'bazowa', 'Prędkość wiatru w momencie pomiaru [m/s].'),
        'rain_mm': ('numeryczna', 'bazowa', 'Opad w momencie pomiaru [mm].'),
        'cloud_cover': ('numeryczna', 'bazowa', 'Zachmurzenie w momencie pomiaru [%].'),
        'pressure': ('numeryczna', 'bazowa', 'Ciśnienie atmosferyczne w momencie pomiaru [hPa].'),
        'hour_of_day': ('numeryczna', 'czasowa', 'Godzina pomiaru (0-23), cecha cykliczności dobowej.'),
        'day_of_week': ('numeryczna', 'czasowa', 'Dzień tygodnia (0=poniedziałek ... 6=niedziela).'),
        'wind_direction_sin': ('numeryczna', 'kategoryczna (cykliczna)',
                                'Sinus kierunku wiatru w radianach - cykliczna reprezentacja stopni (0-360°).'),
        'wind_direction_cos': ('numeryczna', 'kategoryczna (cykliczna)',
                                'Kosinus kierunku wiatru w radianach - cykliczna reprezentacja stopni (0-360°).'),
        'temp_rolling_mean_6h': ('numeryczna', 'krocząca',
                                  'Średnia temperatura z ostatnich 6h, bez bieżącej godziny (shift(1)+rolling).'),
        'rain_rolling_max_12h': ('numeryczna', 'krocząca',
                                  'Maksymalny opad z ostatnich 12h, bez bieżącej godziny (shift(1)+rolling).'),
        'pressure_delta_3h': ('numeryczna', 'krocząca (trend)',
                               'Zmiana ciśnienia w ciągu ostatnich 3h (shift(1) - shift(4)); spadek może sygnalizować pogorszenie pogody.'),
    }

    rows = []
    for col in feature_columns:
        if col in descriptions:
            dtype, category, desc = descriptions[col]
        elif col.startswith('temp_lag_'):
            lag = col.split('_')[-1]
            dtype, category, desc = ('numeryczna', 'opóźniona (lag)',
                                      f'Temperatura z {lag} przed punktem prognozy.')
        elif col.startswith('humidity_lag_'):
            lag = col.split('_')[-1]
            dtype, category, desc = ('numeryczna', 'opóźniona (lag)',
                                      f'Wilgotność z {lag} przed punktem prognozy.')
        elif col.startswith('wind_lag_'):
            lag = col.split('_')[-1]
            dtype, category, desc = ('numeryczna', 'opóźniona (lag)',
                                      f'Prędkość wiatru z {lag} przed punktem prognozy.')
        elif col.startswith('pressure_lag_'):
            lag = col.split('_')[-1]
            dtype, category, desc = ('numeryczna', 'opóźniona (lag)',
                                      f'Ciśnienie atmosferyczne z {lag} przed punktem prognozy.')
        elif col.startswith('wind_direction_'):
            direction = col.split('_')[-1]
            dtype, category, desc = ('binarna (one-hot)', 'kategoryczna',
                                      f'Wskaźnik kierunku wiatru = {direction} (drop_first=True, brak kolumny referencyjnej).')
        else:
            dtype, category, desc = ('nieznana', 'nieznana', 'Brak opisu')

        rows.append({
            'feature_name': col,
            'data_type': dtype,
            'category': category,
            'description': desc,
        })

    dictionary_df = pd.DataFrame(rows)
    dict_path = os.path.join(PROCESSED_DIR, "feature_dictionary.csv")
    dictionary_df.to_csv(dict_path, index=False)
    print(f"\nPełny słownik cech ({len(dictionary_df)} cech) zapisany do: {dict_path}")
    return dictionary_df


# Generacja pełnego słownika cech jako trwały artefakt
feature_dictionary = build_feature_dictionary(X.columns)
print("\npodgląd pierwszych 5 kolumn słownika cech".format(len(feature_dictionary)))
print(feature_dictionary.head(5).to_string(index=False))

# Raport wynikowy
def plot_predicted_vs_actual(y_test, predictions, output_path):
    #Porównanie przewidywanej temperaturuy i rzeczywistej
    fig, ax = plt.subplots(figsize=(10, 5))
    x_axis = range(len(y_test))
    ax.plot(x_axis, y_test.values, label="Rzeczywista temp", marker='o', markersize=3, linewidth=1)
    ax.plot(x_axis, predictions, label="Przewidywana temp", marker='x', markersize=3, linewidth=1)
    ax.set_xlabel("Indeks")
    ax.set_ylabel("Temperatura [°C]")
    ax.set_title("Predicted vs Actual")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=120)
    plt.close(fig)


plot_path = os.path.join(REPORTS_DIR, "predicted_vs_actual.png")
plot_predicted_vs_actual(y_test, predictions, plot_path)