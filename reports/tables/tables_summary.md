# Tabelle Risultati — Lombardy Rail Delays


## 1. Top 10 Nodi Critici della Rete Lombarda
| canonical_name   |   total_stop_events |   avg_arr_delay |   avg_dwell_delta |   pct_cancelled_stops |   betweenness |   pagerank |
|:-----------------|--------------------:|----------------:|------------------:|----------------------:|--------------:|-----------:|
| Brescia          |              103889 |            4.44 |             1.944 |                  1.77 |        0.1954 |    0.01762 |
| Milano Lambrate  |              141259 |            3.47 |             1.628 |                  2.81 |        0.2254 |    0.01449 |
| Milano Centrale  |              217195 |            5.86 |             2.53  |                  2.09 |        0.2043 |    0.01446 |
| Pavia            |               95187 |            4.42 |             2.197 |                  3.49 |        0.2718 |    0.01443 |
| Milano Rogoredo  |              203334 |            3.55 |             2.054 |                  3.77 |        0.3885 |    0.01435 |
| Monza            |              135413 |            3.39 |             1.793 |                  3.68 |        0.2437 |    0.012   |
| Pioltello Limito |               90427 |            2.88 |             1.695 |                  3.66 |        0.076  |    0.00999 |
| Lodi             |               65182 |            3.5  |             2.003 |                  3.29 |        0.1583 |    0.0098  |
| Treviglio        |               83745 |            1.65 |             1.453 |                  3.9  |        0.0454 |    0.0098  |
| Rho Fiera Milano |              111277 |            3.91 |             1.717 |                  2.89 |        0.1452 |    0.00915 |


## 2. Impatto Olimpiadi Milano Cortina 2026 (DiD)
| period          | corridor_group    |   days |   avg_daily_runs |   mean_arr_delay |   p90_arr_delay |   disruption_pct |   cancel_pct |
|:----------------|:------------------|-------:|-----------------:|-----------------:|----------------:|-----------------:|-------------:|
| 1_Pre_Olympics  | Control_Commuter  |     84 |          1797.99 |             2.5  |            8.01 |            19.69 |         3.25 |
| 1_Pre_Olympics  | Olympic_Corridors |     84 |           273.86 |             2.55 |            7.29 |            16.92 |         3.35 |
| 2_Olympics      | Control_Commuter  |     15 |          2015.07 |             2.39 |            7.47 |            17.77 |         2.19 |
| 2_Olympics      | Olympic_Corridors |     15 |           305.6  |             1.84 |            5.34 |            11.63 |         2.41 |
| 3_Paralympics   | Control_Commuter  |     10 |          1897.4  |             2.23 |            7    |            16.26 |         1.87 |
| 3_Paralympics   | Olympic_Corridors |     10 |           286.1  |             1.17 |            4.42 |             8    |         1.71 |
| 4_Post_Olympics | Control_Commuter  |    233 |          1879.02 |             2.59 |            7.78 |            18.46 |         2.99 |
| 4_Post_Olympics | Olympic_Corridors |    233 |           279.17 |             2.51 |            7.03 |            15.86 |         3.04 |


## 3. Modello Cox Proportional Hazards (Riassorbimento Ritardi)
| covariate        |    coef |   hazard_ratio |   se_coef |   p_value |
|:-----------------|--------:|---------------:|----------:|----------:|
| init_delay       | -0.1469 |         0.8634 |    0.0022 |    0      |
| is_trenord_bin   | -1.4828 |         0.227  |    0.0197 |    0      |
| is_lp_bin        | -0.0109 |         0.9891 |    0.024  |    0.6493 |
| is_olympics      |  0.168  |         1.183  |    0.038  |    0      |
| has_major_notice | -0.0594 |         0.9423 |    0.0186 |    0.0014 |


## 4. Impatto Marginale Avvisi RFI/TI (OLS HC3)
| event_type                          |   days_active |   delta_delay_min |   delay_se |   delay_p |   delta_disruption_pct |   disruption_p |   delta_cancel_pct |   cancel_p |
|:------------------------------------|--------------:|------------------:|-----------:|----------:|-----------------------:|---------------:|-------------------:|-----------:|
| Sciopero ferroviario                |            38 |             0.534 |      0.181 |    0.0032 |                 11.108 |         0      |             11.229 |     0.0001 |
| Investimento / Autorità giudiziaria |           110 |             0.158 |      0.098 |    0.1053 |                 -0.044 |         0.9516 |             -0.131 |     0.8503 |
| Maltempo / Allerta meteo            |            27 |             0.501 |      0.245 |    0.0411 |                  1.374 |         0.2713 |             -0.389 |     0.6577 |
| Guasto infrastruttura / RFI         |           234 |             0.218 |      0.091 |    0.0167 |                  0.82  |         0.2296 |              0.15  |     0.8165 |
| Forze dell'ordine / Emergenza bordo |           102 |             0.048 |      0.094 |    0.6132 |                  0.372 |         0.5311 |             -0.128 |     0.7878 |
| Lavori / Cantieri programmati       |           346 |             0.233 |      0.244 |    0.34   |                  1.009 |         0.5283 |             -0.438 |     0.7508 |
| Giorno festivo / Weekend            |           109 |            -1.025 |      0.092 |    0      |                 -4.936 |         0      |              0.037 |     0.9596 |
