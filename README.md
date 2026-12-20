# lmtop

Terminalowy panel do modeli LM Studio — nakładka na polecenie `lms`. Pokazuje modele na dysku, modele załadowane do pamięci, stan serwera i zajętość RAM; pozwala ładować modele z wybranymi parametrami i je zwalniać.

## Uruchomienie

```
lmtop
```

albo bezpośrednio `python3 ~/Projects/lmtop/lmtop.py`. Wymaga Pythona 3 (bez dodatkowych pakietów) i `lms` w PATH albo w `~/.lmstudio/bin/lms`. Pliki `lmtop.py` i `terminal_ui.py` powinny być w tym samym katalogu.

W terminalach obsługujących True Color lmtop używa palety RGB i odświeża tylko zmienione wiersze. Aby wymusić standardowy tryb curses, uruchom `LMTOP_COLOR=256 lmtop`. Wciśnij `?`, żeby wyświetlić pomoc.

## Pamięć i kontekst

Panel **ram** pokazuje bieżące zużycie RAM całego Maca w GiB, obliczone z `vm_stat` według kategorii [Monitora aktywności macOS](https://support.apple.com/guide/activity-monitor/view-memory-usage-actmntr1004/mac). Obejmuje pamięć aplikacji (strony anonimowe pomniejszone o łatwo odzyskiwalne), pamięć zablokowaną oraz fizyczną pamięć zajętą przez kompresor. Wiersz **W tym skompresowana** pokazuje część tej sumy. Wartość **Pozostało** to pojemność pomniejszona o użycie. Obejmuje też miejsce zajmowane przez pamięć podręczną plików.

Pasek i wykres historii mają wspólną legendę. Jeśli wszystkie instancje działają lokalnie na llama.cpp i lmtop rozpoznaje ich procesy, zobaczysz w nagłówku sumę RSS odczytaną przez `ps`. Podział jest orientacyjny. RSS procesu i systemowe liczniki stron mają różne definicje, dlatego pozostała część RAM nie jest niezależnym pomiarem pamięci systemu.

| Kolor | Składnik | Sposób obliczenia |
|---|---|---|
| Niebieski | System i inne aplikacje | Zajęty RAM po odjęciu RSS procesów silnika |
| Zielony | Model | Rozmiar plików jako przybliżenie pamięci wag |
| Fioletowy | Kontekst i bufory | Pozostała część RSS, w tym narzut silnika |

System może współdzielić lub kompresować strony pamięci. Pliki modelu mogą być tylko częściowo w RAM. Z tego powodu z RSS nie da się dokładnie wydzielić samego cache KV. Jeśli dane nie pozwalają na spójny podział, pasek pokazuje całkowite użycie jednym kolorem.

Gdy RSS jest niedostępne, **Podział RAM wg szacunku** oznacza, że lmtop korzysta z prognozy LM Studio. Zielona część obejmuje model z kontekstem do 4 096 tokenów. Fioletowa pokazuje przyrost ponad tę długość. Prognoza przekraczająca aktualne zajęcie RAM jest wyświetlana osobno.

W tabeli **załadowane** rozmiary są w dziesiętnych GB. **Pliki** to rozmiar na dysku, **Kontekst** to limit tokenów, **~Pamięć** to prognoza dla tego limitu, a **~Ponad 4k** to przyrost względem 4 096 tokenów. Do obu prognoz lmtop używa [`lms load --estimate-only`](https://lmstudio.ai/docs/cli/local-models/load) z równoległością z `lms ps` i pozostałymi ustawieniami domyślnymi LM Studio.

## Aktywność

Panel **Załadowane** śledzi aktywny model. Aby przypiąć podgląd do wybranej instancji, przejdź do tego panelu klawiszem `Tab` i wybierz wiersz strzałkami.

Widać kolejkę i czas od wykrycia bieżącej fazy pracy. Jeśli silnik llama.cpp wysyła liczniki, podczas generacji pojawiają się liczba tokenów i tempo w tok/s. Oznaczenie `(3 s)` wskazuje średnią z ostatnich trzech sekund. Przy równoległych zapytaniach widać ostatnio zgłoszony pomiar pojedynczego zadania.

Po zakończeniu generacji panel **ostatnia** pokazuje tokeny wejścia → wyjścia, średnie tempo, czas do pierwszego tokenu i czas całkowity. Przy dostatecznej wysokości okna panel **odpowiedzi** mieści do 12 wyników z bieżącej sesji. Dane pochodzą z [`lms log stream`](https://lmstudio.ai/docs/cli/serve/log-stream). lmtop przechowuje identyfikatory modeli, liczniki i czasy w pamięci. Treść odpowiedzi jest pomijana.

Wykresy zapisują jedną próbkę na sekundę. Najnowsza trafia na prawą krawędź. Długość historii na ekranie zależy od szerokości okna. Minimalny rozmiar terminala to 78×16.

Gdy brakuje próbek tempa, prawy panel porównuje prognozy pamięci, a w wyższych oknach pokazuje też sumy tokenów i liczbę odpowiedzi dla identyfikatora modelu w tej sesji. Wykorzystanie okna jest obliczane z liczby tokenów wejścia i wyjścia ostatniej odpowiedzi oraz z ustawionego limitu.

## Klawisze

| Klawisz | Działanie |
|---|---|
| `↑` `↓` (`k` `j`) | wybór wiersza |
| `Tab` | przełączenie panelu: Załadowane / Na dysku |
| `Enter` | formularz ładowania wybranego modelu |
| `u` | zwolnienie wybranego modelu |
| `U` | zwolnienie wszystkich modeli |
| `s` | uruchomienie lub zatrzymanie serwera |
| `r` | odświeżenie listy |
| `?` | pomoc i objaśnienia pomiarów |
| `q` | wyjście |

## Formularz ładowania

Pola: kontekst, GPU (`auto`, `max`, `off` albo ułamek 0–1), równoległość, TTL i identyfikator. Puste pole oznacza ustawienie domyślne LM Studio. Pod polami widać polecenie `lms load`, które zostanie wykonane.

- `Enter` — załaduj
- `Ctrl+E` — oszacuj zużycie pamięci bez ładowania
- `←` / `→` w polu kontekstu — poprzedni lub następny typowy rozmiar okna, do limitu modelu
- `Esc` — anuluj

Ostatnio użyte parametry każdego modelu są zapamiętywane w `~/.config/lmtop/params.json`.
