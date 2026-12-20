# lmtop

Terminalowy panel do [LM Studio](https://lmstudio.ai/) na macOS. Pokazuje aktywność modelu, tempo generowania tokenów, obciążenie CPU i GPU oraz zużycie RAM. Pozwala ładować, przeładowywać i zwalniać modele.

## Uruchomienie

Potrzebujesz Pythona 3 i polecenia `lms` z LM Studio. Nie trzeba instalować dodatkowych pakietów Pythona.

```sh
git clone https://github.com/zbyhoo/lmtop.git
cd lmtop
python3 lmtop.py
```

## Obsługa

| Klawisz | Działanie |
| --- | --- |
| `↑` `↓` / `Tab` | Wybierz model lub przełącz panel |
| `o` | Otwórz historię odpowiedzi z bieżącej sesji |
| `↑` `↓` w historii | Wybierz nowszą lub starszą odpowiedź |
| `PgUp` `PgDn` lub `←` `→` | Przewiń tekst odpowiedzi o stronę |
| `Home` `End` / `Esc` | Przejdź do początku lub końca tekstu / wróć do panelu |
| `Enter` | Ustaw kontekst, GPU, równoległość, TTL i identyfikator |
| `/` i `*` | Zmniejsz kontekst o połowę lub podwój go w formularzu |
| `Ctrl+E` | Oszacuj pamięć przed załadowaniem |
| `u` / `s` | Zwolnij model lub przełącz serwer API |
| `t` | Przełącz motyw między paletą terminala a wariantem w stylu btop |
| `?` / `q` | Pokaż pomoc lub zakończ |

## Odczyty

**Model** pokazuje stan, kolejkę, tokeny i czas odpowiedzi. W trakcie generowania widać tempo w tok/s, gdy silnik raportuje liczniki. Krótkie odpowiedzi mogą mieć tylko wynik końcowy. Przy jednym załadowanym modelu lmtop pokazuje też postęp czytania wejścia, jeśli serwer go raportuje.

**Odpowiedzi** pokazują przebieg pracy i ostatni ukończony tekst wybranego modelu. LM Studio udostępnia tekst w logach po zakończeniu generowania. Klawisz `o` otwiera pełnoekranowy podgląd ze statystykami i listą odpowiedzi wszystkich modeli. Nowa odpowiedź nie przesuwa czytanego wpisu, dopóki jest on w historii.

lmtop przechowuje w pamięci do 12 ostatnich odpowiedzi odebranych od uruchomienia, do 65 536 znaków każda. Nie zapisuje tekstu na dysku ani nie gromadzi treści zapytań.

**CPU i GPU** mają wykresy obok siebie z tą samą osią czasu. Najnowsza próbka jest po prawej. W niskim oknie odczyty trafiają do górnego paska.

**CPU** podaje obciążenie całego Maca i silnika modelu w LM Studio. Dla modeli llama.cpp LM Studio uruchamia proces `llama-server`. Wszystkie rdzenie razem to 100%. Jeśli Mac wykorzystuje 40% CPU, a silnik 10%, udział silnika w zajętym CPU wynosi 25%. Pomiar wymaga dwóch odczytów.

Na wykresie **↑ Pozostałe** rośnie w górę od środkowej linii, a **↓ LLM** w dół. Dla powyższego przykładu górna część pokaże 30%, a dolna 10%. Obie mają wspólną skalę podaną pod wykresem.

Przy kilku instancjach llama.cpp panel podaje sumę dla procesów LM Studio. Gdy liczba procesów nie pasuje do liczby instancji lub silnik nie udostępnia osobnego procesu `llama-server`, zamiast wyniku pojawia się `—`.

**GPU** pokazuje obciążenie całego Maca w skali 0–100%. Obejmuje też inne aplikacje. Średnia i szczyt dotyczą dostępnych próbek z widocznego okresu. Gdy `ioreg` nie udostępnia licznika lub wykrywa kilka akceleratorów, panel pokazuje `—`.

**RAM** pokazuje bieżące użycie pamięci całego Maca. Wartości z `~` to szacunki. Gdy jest na to miejsce i dostępny jest podział pamięci, system, modele i kontekst mają osobne wykresy. Każdy pokazuje procent całej pamięci fizycznej.

## Kolory

Domyślny motyw `btop` ma czarne tło. Klawisz `t` przełącza go na kolory aktywnego motywu terminala i z powrotem. Wybór obowiązuje do końca sesji. Aby zacząć od palety terminala, uruchom `LMTOP_THEME=terminal python3 lmtop.py`.
