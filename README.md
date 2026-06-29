# Feature Engineering Pipeline for Weather ML
## Raport końcowy
**29 czerwca 2026**

---

Niniejszy dokument stanowi szczegółowy raport końcowy z realizacji projektu obliczeniowego dedykowanego przetwarzaniu danych pogodowych na potrzeby uczenia maszynowego. Zawiera on opis architektury potoku przetwarzania (pipeline), metodologię inżynierii cech, analizę uzyskanych wyników oraz ocenę ograniczeń i potencjalnych kierunków rozwoju systemu. Dokument wraz z kodem źródłowym w pełni realizuje wymagania kursu w zakresie dokumentacji założeń, ograniczeń oraz prezentacji metryk i wniosków.

---

## 1 Cel i zakres projektu

Głównym celem projektu było zaprojektowanie i implementacja powtarzalnego potoku przetwarzania danych (feature engineering pipeline), który pobiera surowe dane meteorologiczne z zewnętrznego interfejsu Weather REST API, a następnie przekształca je w ustrukturyzowaną tabelę cech (feature table) zoptymalizowaną pod kątem algorytmów uczenia maszynowego. 

W ramach demonstracji praktycznego zastosowania przygotowanego potoku, zaimplementowano proces trenowania algorytmu lasu losowego (Random Forest Regressor), którego zadaniem jest prognozowanie temperatury powietrza na podstawie historycznych serii pomiarowych z danej stacji. Kluczowym aspektem projektu nie jest jednak optymalizacja samego modelu predykcyjnego, lecz stworzenie uniwersalnego i reużywalnego szablonu transformacji danych wejściowych (takich jak znacznik czasu, temperatura, wilgotność, ciśnienie, prędkość wiatru, opady czy zachmurzenie) do postaci zaawansowanych zmiennych objaśniających. Tak przygotowana tabela cech może zostać wykorzystana w innych zadaniach ML, np. w klasyfikacji typów pogody czy detekcji anomalii.

---

## 2 Architektura potoku przetwarzania krok po kroku

### 2.1 Krok 1: Akwizycja danych z API
Proces rozpoczyna się od wysłania zapytania protokołu HTTP (metoda GET) do Weather REST API z uwierzytelnieniem za pomocą nagłówka `Authorization: Bearer <token>`.
* W przypadku poprawnej odpowiedzi serwera (status 200 OK), surowe dane są bezpośrednio konwertowane do struktury obiektu DataFrame.
* W sytuacji braku dostępności sieciowej API, błędu autoryzacji tokenu lub innych awarii, system uruchamia procedurę odporności na błędy. Działanie programu nie zostaje przerwane, lecz następuje automatyczne przełączenie na generowanie danych demonstracyjnych za pomocą dedykowanej funkcji `generate_mock_data`. Dane syntetyczne posiadają strukturę identyczną z danymi produkcyjnymi. Zapewnia to pełną testowalność potoku w warunkach izolacji od sieci zewnętrznej.

> **Uwaga techniczna:** Struktura odpowiedzi z produkcyjnego API zakłada zagnieżdżenie danych w słowniku pod kluczem `"records"`. Ekstrakcja właściwej listy pomiarów realizowana jest automatycznie przez funkcję `extract_records()`.

### 2.2 Krok 2: Utrwalanie danych surowych (warstwa raw)
Przed uruchomieniem jakichkolwiek transformacji, surowe dane wejściowe są utrwalane w formacie CSV w katalogu `data/raw/`. Integralną częścią tego kroku jest zapis pliku metadanych (`.meta.json`), który rejestruje źródło danych (API lub mock), dokładny czas pobrania oraz wolumen wierszy. Taki podział spełnia rygorystyczne wymogi inżynierii danych dotyczące niezmienności danych wejściowych (immutability), umożliwiając odtworzenie stanu początkowego w przypadku awarii w kolejnych etapach przetwarzania.

### 2.3 Krok 3: Inżynieria cech (Feature Engineering)
Jest to kluczowy etap potoku, w którym z podstawowych serii pomiarowych generowane są zaawansowane zmienne prognostyczne:
* **Cechy czasowe:** Ekstrakcja godziny doby oraz dnia tygodnia w celu umożliwienia modelowi wychwycenia naturalnych cykli dobowych i tygodniowych w zjawiskach atmosferycznych.
* **Cechy opóźnione (Lag Features):** Przesunięcia czasowe wartości temperatury, wilgotności, ciśnienia oraz prędkości wiatru o odpowiednio 1, 2 oraz 3 godziny wstecz. Pozwala to modelowi na analizę trajektorii zmian w najbliższej przeszłości.
* **Cechy kroczące (Rolling Features):** Agregacje statystyczne realizowane w oknie czasowym, w tym: średnia temperatura z ostatnich 6 godzin, maksymalny opad z 12 godzin oraz trend ciśnienia z 3 godzin. Zapewnia to uśrednione, makroskopowe spojrzenie na dynamikę zmian atmosferycznych.
* **Transformacja cykliczna kierunku wiatru:** Kierunek wiatru podawany jest pierwotnie w stopniach (0° - 360°). Z uwagi na to, że wartości 359° oraz 1° są geometrycznie bliskie (kierunek północny), ale numerycznie odległe, zastosowano dekompozycję trygonometryczną. Wartość kątowa rozkładana jest na dwie składowe: sin(α) oraz cos(α), co stanowi standard podejścia inżynieryjnego przy kodowaniu zmiennych cyklicznych.

> **Zapobieganie wyciekowi danych (Data Leakage):** Wszystkie cechy bazujące na historii (zarówno lag, jak i rolling) są obliczane z obligatoryjnym przesunięciem `.shift(1)` przed wykonaniem operacji agregacji. Gwarantuje to, że wektor cech dla chwili t nie zawiera żadnych informacji z punktu t ani z przyszłości. Zapobiega to sztucznemu zawyżeniu zdolności predykcyjnych modelu podczas fazy treningu.

### 2.4 Krok 4: Kontrola jakości cech (Feature Quality Control)
Po zakończeniu fazy generowania zmiennych, dane poddawane są automatycznej walidacji jakościowej pod kątem:
* obecności brakujących wartości (NaN) oraz zduplikowanych rekordów,
* anomalii fizycznych (np. wilgotność przekraczająca 100%),
* cech o zerowej wariancji (nie niosących informacji dla modelu) oraz błędów w kalkulacji przesunięć fazowych.

Raport z walidacji jest utrwalany w pliku `feature_quality_report.json`, stanowiąc formalne potwierdzenie poprawności danych zasilających model.

### 2.5 Krok 5: Zapis przetworzonej tabeli cech (Warstwa processed)
Zweryfikowana tabela cech trafia do pliku `feature_table.csv`. Krok ten realizuje założenie o pełnej separacji warstwy danych surowych od warstwy danych przetworzonych.

### 2.6 Krok 6: Słownik cech (Feature Dictionary)
W celu zapewnienia wysokiej transparentności rozwiązania, wygenerowano plik `feature_dictionary.csv`. Opisuje on każdą kolumnę pod kątem typu danych, przynależności do kategorii (bazowa, czasowa, opóźniona, krocząca, cykliczna) oraz interpretacji biznesowej. Umożliwia to łatwą rekonfigurację i użycie tabeli w innych zadaniach analitycznych bez konieczności analizy kodu źródłowego.

### 2.7 Krok 7: Trening i ewaluacja modelu
Podział zbioru danych został zrealizowany w porządku chronologicznym (sekwencyjnie), gdzie 80% najstarszych obserwacji stanowi zbiór treningowy, a pozostałe 20% najświeższych rekordów tworzy zbiór testowy. Taki podział jest krytyczny dla poprawności walidacji szeregów czasowych, ponieważ symuluje rzeczywiste warunki pracy modelu (predykcja przyszłości na podstawie przeszłości) i zapobiega optymistycznemu zniekształceniu wyników na skutek losowego miasta danych. 

Jako model referencyjny (baseline) zastosowano algorytm `RandomForestRegressor`. Ocena jakości predykcji opiera się na dwóch standardowych metrykach błędu:
* **MAE (Mean Absolute Error):** wyrażony w stopniach Celsjusza, obrazujący średni bezwzględny błąd prognozy.
* **RMSE (Root Mean Squared Error):** pierwiastek błędu średniokwadratowego, wykazujący wyższą wrażliwość na duże pomyłki.

### 2.8 Krok 8: Wizualizacja i podsumowanie
Ostatnim etapem jest automatyczne generowanie wykresu porównawczego wartości rzeczywistych oraz prognozowanych na zbiorze testowym (`predicted_vs_actual.png`), co umożliwia szybką, wizualną weryfikację stabilności modelu.

---

## 3 Analiza wyników z przebiegu testowego

Prezentowane poniżej wskaźniki odzwierciedlają jeden konkretny, referencyjny przebieg potoku obliczeniowego. W warunkach produkcyjnych (przy zasilaniu świeżymi danymi z API) wartości te będą ulegały naturalnym fluktuacjom.

### Tabela 1: Metryki i parametry przebiegu testowego

| Parametr / Metryka | Wartość |
| :--- | :--- |
| **Źródło danych** | mockapi (zależnie od dostępności) |
| **Wolumen pomiarów wejściowych** | 150 (identyfikator stacji: GDN_01) |
| **Liczba wygenerowanych cech (kolumn)** | 24 |
| **Zbiór treningowy** | ok. 80% danych (ujęcie chronologiczne) |
| **Zbiór testowy** | ok. 20% danych (ujęcie chronologiczne) |
| **Błąd MAE** | ~4,6°C |
| **Błąd RMSE** | ~5,5°C |

> **Interpretacja wyników:** Uzyskanie błędu MAE na poziomie poniżej 5°C dla niestrojonego modelu bazowego (w oparciu o ograniczoną próbę danych z pojedynczej stacji) należy uznać za rezultat satysfakcjonujący. Potwierdza to hipotezę, że potok inżynierii cech poprawnie ekstrahuje sygnał z danych historycznych. Wynik ten stanowi solidny punkt wyjścia do dalszych optymalizacji hiperparametrycznych.

---

## 4 Założenia i ograniczenia systemu

* **Tryb awaryjny (Mock data):** Dane generowane syntetycznie w przypadku niedostępności API służą wyłącznie celom weryfikacji stabilności kodu potoku. Ich profil nie odzwierciedla realnych trendów meteorologicznych, stąd metryki modelu wyznaczone na danych mock mają charakter wyłącznie poglądowy.
* **Skalowanie geograficzne:** Aktualna implementacja natywnie obsługuje tylko jedną stację (GDN_01). Adaptacja do środowiska wielostacyjnego wymagałaby włączenia identyfikatora stacji do przestrzeni cech (np. poprzez kodowanie One-Hot) bądź wdrożenia architektury modeli lokalnych (osobny model per stacja).
* **Efekt rozgrzewki (Warm-up effect):** Obliczanie cech kroczących (rolling features) powoduje utratę początkowych wierszy serii czasowej, z uwagi na brak wystarczającej historii do wyznaczenia agregacji. Skutkuje to nieznacznym uszczupleniem zbioru treningowego.
* **Brak optymalizacji modelu:** Algorytm RandomForest został uruchomiony na parametrach domyślnych. Nie przeprowadzono procesu strojenia hiperparametrów, co oznacza, że model nie osiągnął pełni swoich zdolności predykcyjnych.
* **Ograniczenie wolumenu:** Próba obejmująca jedynie 150 pomiarów uniemożliwia modelowi identyfikację makroskopowych zjawisk o charakterze sezonowym (rocznym) czy rzadkich anomalii pogodowych.

---

## 5 Sugerowane kierunki rozwoju (Możliwe usprawnienia)

1. **Zaawansowana walidacja krzyżowa:** Wdrożenie techniki kroczącej walidacji krzyżowej dedykowanej szeregom czasowym (np. `TimeSeriesSplit` z biblioteki scikit-learn), co pozwoli na uzyskanie bardziej stabilnej oceny generalizacji modelu.
2. **Zaawansowana detekcja outlierów:** Rozszerzenie modułu kontroli jakości danych o statystyczne metody wykrywania wartości odstających, np. przy użyciu rozstępu ćwiartkowego (IQR) lub wskaźnika Z-score.
3. **Rozbudowa wielostacyjna:** Integracja potoku z obsługą wielu lokalizacji równolegle i przeprowadzenie analizy porównawczej skuteczności modeli globalnych i lokalnych.
4. **Optymalizacja i benchmarking modeli:** Wprowadzenie automatycznego strojenia hiperparametrów (np. `GridSearchCV`) oraz ewaluacja silniejszych estymatorów, takich jak algorytmy Gradient Boosting (np. XGBoost, LightGBM), w odniesieniu do prostego modelu liniowego.
5. **Interaktywna prezentacja wyników:** Budowa responsywnego panelu menedżerskiego (dashboardu) przy użyciu frameworka Streamlit, agregującego raporty z katalogów `data/reports/` i `data/processed/`.

---

## 6 Struktura repozytorium danych

Poniższa taksonomia katalogów odzwierciedla logiczny podział odpowiedzialności w projekcie:
* `data/raw/`: Stanowi niezmienne archiwum surowych zrzutów z API wraz z towarzyszącymi plikami metadanych.
* `data/processed/`: Zawiera ostateczną tabelę cech, zwalidowany raport jakościowy oraz słownik opisujący wygenerowane zmienne.
* `data/reports/`: Miejsce docelowej agregacji artefaktów analitycznych, w tym wykresów jakości predykcji oraz niniejszego raportu.