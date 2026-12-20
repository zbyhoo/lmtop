# lmtop

Terminalowy panel do [LM Studio](https://lmstudio.ai/) na macOS. Pokazuje użycie RAM, koszt długiego kontekstu i tempo generowania tokenów. Pozwala ładować, przeładowywać i zwalniać modele.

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
| `Enter` | Ustaw kontekst, GPU, równoległość, TTL i identyfikator |
| `/` i `*` | Zmniejsz kontekst o połowę lub podwój go w formularzu |
| `Ctrl+E` | Oszacuj pamięć przed załadowaniem |
| `u` / `s` | Zwolnij model lub przełącz serwer API |
| `?` / `q` | Pokaż pomoc lub zakończ |

**RAM** pokazuje bieżące użycie pamięci całego Maca. Podział na model i kontekst jest przybliżony. Wartości z `~` to szacunki. Tempo na żywo pojawia się, gdy silnik udostępnia liczniki.
