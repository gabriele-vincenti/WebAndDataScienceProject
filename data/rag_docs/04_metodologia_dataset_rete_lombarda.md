# Documentazione Tecnica Dataset e Modelli Analitici — Lombardy Rail Delays

## 1. Perimetro Temporale e Fonti Dati
Il database analitico (`lombardy_rail.duckdb`) copre **382 giorni** dal **1° novembre 2025 al 17 novembre 2026**, integrando:
- Orario programmato GTFS ufficiale Trenord (60 direttrici commerciali, 494 fermate di rete);
- Rilevazioni reali TrainStats (`1.448.525 corse` con transito in Lombardia, `18.268.372 eventi fermata`);
- Comunicato infomobilità RFI e Trenitalia (`7.326 avvisi unici`, di cui `2.782 rilevanti per la Lombardia`).
Sono documentati due giorni con gap di raccolta dati (`has_data_gap = TRUE`): `2026-06-28` (archivio sorgente corrotto) e `2026-07-07` (file giornaliero mancante), sistematicamente esclusi dalle stime causali.

## 2. Definizioni Operative
- **Soglia di puntualità:** Una corsa o fermata è considerata regolare se il ritardo è $\le 5	ext{ minuti}$ (`arr_delay_min <= 5`), e in ritardo (`delayed`) se $> 5	ext{ minuti}$.
- **Propagazione su arco ($u 	o v$):** $\Delta d = d_{	ext{arr}}(v) - d_{	ext{dep}}(u)$. Misura l'amplificazione o l'assorbimento del ritardo lungo la tratta tra due fermate consecutive.
- **Impatto Olimpiadi Milano Cortina 2026:** Valutato tramite modello *Difference-in-Differences (DiD)* con errori standard robusti HC3 confrontando i corridoi olimpici (direttrici Valtellina verso Colico/Sondrio/Tirano e collegamenti Malpensa Express) rispetto ai corridoi pendolari di controllo nei periodi Pre-Olimpiadi, Olimpiadi (`2026-02-06` – `2026-02-22`), Paralimpiadi (`2026-03-06` – `2026-03-15`) e Post-Olimpiadi.
- **Survival Analysis (Kaplan-Meier e Cox PH):** Modella il numero di fermate consecutive necessarie affinché un treno con ritardo iniziale $\ge 10	ext{ min}$ rientri sotto la soglia di puntualità ($\le 5	ext{ min}$), trattando come *right-censored* le corse che terminano la corsa o vengono soppresse ancora in ritardo.
