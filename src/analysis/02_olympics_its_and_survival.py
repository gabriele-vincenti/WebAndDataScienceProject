from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import statsmodels.api as sm
import statsmodels.formula.api as smf

DB_PATH = Path("data/lombardy_rail.duckdb")


def fit_kaplan_meier(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Stimatore Kaplan-Meier esatto con varianza di Greenwood (gestisce right-censoring)."""
    rows = []
    for grp, gdf in df.groupby(group_col):
        t = gdf["duration_stops"].to_numpy(dtype=int)
        e = gdf["event_recovered"].to_numpy(dtype=int)
        max_t = min(int(t.max()), 25)
        surv = 1.0
        var_sum = 0.0
        rows.append({"group_name": str(grp), "stop_step": 0, "at_risk": int(len(t)), "events": 0, "survival_prob": 1.0, "ci_lower": 1.0, "ci_upper": 1.0})
        for step in range(1, max_t + 1):
            n_risk = int(np.sum(t >= step))
            d_ev = int(np.sum((t == step) & (e == 1)))
            if n_risk == 0:
                break
            if d_ev > 0:
                surv *= (1.0 - d_ev / n_risk)
                if n_risk > d_ev:
                    var_sum += d_ev / (n_risk * (n_risk - d_ev))
            se = surv * np.sqrt(var_sum)
            rows.append({
                "group_name": str(grp),
                "stop_step": step,
                "at_risk": n_risk,
                "events": d_ev,
                "survival_prob": round(float(surv), 4),
                "ci_lower": round(float(max(0.0, surv - 1.96 * se)), 4),
                "ci_upper": round(float(min(1.0, surv + 1.96 * se)), 4),
            })
    return pd.DataFrame(rows)


def main():
    con = duckdb.connect(str(DB_PATH))

    print("1/3 Estrazione panel giornaliero Corridoi Olimpiche vs Controllo (DiD / ITS)...")
    panel_df = con.execute("""
        WITH strike_days AS (
            SELECT DISTINCT notice_date
            FROM rfi_notices
            WHERE event_category = 'sciopero' AND is_lombardy_relevant = TRUE
        ),
        tagged_runs AS (
            SELECT
                r.service_date,
                CASE
                    WHEN rt.route_long_name ILIKE '%Tirano%'
                      OR rt.route_long_name ILIKE '%Sondrio%'
                      OR rt.route_long_name ILIKE '%Colico%'
                      OR rt.route_long_name ILIKE '%Malpensa%'
                    THEN 'Olympic_Corridors'
                    ELSE 'Control_Commuter'
                END AS corridor_group,
                CASE
                    WHEN r.service_date BETWEEN DATE '2026-02-06' AND DATE '2026-02-22' THEN '2_Olympics'
                    WHEN r.service_date BETWEEN DATE '2026-03-06' AND DATE '2026-03-15' THEN '3_Paralympics'
                    WHEN r.service_date < DATE '2026-02-06' THEN '1_Pre_Olympics'
                    ELSE '4_Post_Olympics'
                END AS period,
                r.arr_delay_min,
                r.run_status
            FROM train_runs r
            JOIN routes rt ON r.route_id = rt.route_id
            JOIN daily_ingestion_quality q ON r.service_date = q.service_date
            WHERE r.is_trenord = TRUE
              AND q.has_data_gap = FALSE
              AND r.service_date NOT IN (SELECT notice_date FROM strike_days)
        )
        SELECT
            service_date,
            corridor_group,
            period,
            EXTRACT(ISODOW FROM service_date) IN (6, 7) AS is_weekend,
            COUNT(*) AS n_runs,
            ROUND(AVG(arr_delay_min), 3) AS mean_arr_delay,
            QUANTILE_CONT(arr_delay_min, 0.90) AS p90_arr_delay,
            ROUND(100.0 * SUM(CASE WHEN run_status IN ('delayed', 'cancelled', 'partially_cancelled') THEN 1 ELSE 0 END) / COUNT(*), 3) AS disruption_pct,
            ROUND(100.0 * SUM(CASE WHEN run_status IN ('cancelled', 'partially_cancelled') THEN 1 ELSE 0 END) / COUNT(*), 3) AS cancel_pct
        FROM tagged_runs
        GROUP BY 1, 2, 3, 4
        ORDER BY 1, 2
    """).fetchdf()

    # Conversione esplicita per compatibilita pandas 3.x / statsmodels
    panel_df["corridor_group"] = panel_df["corridor_group"].astype(str)
    panel_df["period"] = panel_df["period"].astype(str)
    panel_df["is_weekend"] = panel_df["is_weekend"].astype(int)
    panel_df["is_olympic_corridor"] = (panel_df["corridor_group"] == "Olympic_Corridors").astype(int)
    panel_df["is_olympics_window"] = (panel_df["period"] == "2_Olympics").astype(int)
    panel_df["is_paralympics_window"] = (panel_df["period"] == "3_Paralympics").astype(int)
    panel_df["is_post_window"] = (panel_df["period"] == "4_Post_Olympics").astype(int)

    # Stima Difference-in-Differences (OLS con standard error robusti HAC/HC3)
    did_delay = smf.ols(
        "mean_arr_delay ~ is_olympic_corridor * is_olympics_window + is_olympic_corridor * is_paralympics_window + is_olympic_corridor * is_post_window + is_weekend",
        data=panel_df
    ).fit(cov_type="HC3")

    did_disrupt = smf.ols(
        "disruption_pct ~ is_olympic_corridor * is_olympics_window + is_olympic_corridor * is_paralympics_window + is_olympic_corridor * is_post_window + is_weekend",
        data=panel_df
    ).fit(cov_type="HC3")

    # Riepilogo per periodo e gruppo + coefficienti DiD
    summary_did = (
        panel_df.groupby(["period", "corridor_group"], as_index=False)
        .agg(
            days=("service_date", "count"),
            avg_daily_runs=("n_runs", "mean"),
            mean_arr_delay=("mean_arr_delay", "mean"),
            p90_arr_delay=("p90_arr_delay", "mean"),
            disruption_pct=("disruption_pct", "mean"),
            cancel_pct=("cancel_pct", "mean"),
        )
        .round(2)
    )

    con.register("tmp_did", pa.Table.from_pandas(summary_did, preserve_index=False))
    con.execute("CREATE OR REPLACE TABLE agg_olympics_did AS SELECT * FROM tmp_did")
    con.unregister("tmp_did")

    print("\n=== RISULTATI OLIMPIADI MILANO CORTINA 2026 (Medie di periodo, esclusi scioperi/gap) ===")
    print(summary_did.to_string(index=False))

    print("\n=== COEFFICIENTI DIFFERENCE-IN-DIFFERENCES (Interazione Corridoio Olimpico x Finestra) ===")
    for term in ["is_olympic_corridor:is_olympics_window", "is_olympic_corridor:is_paralympics_window", "is_olympic_corridor:is_post_window"]:
        b_d, p_d = did_delay.params[term], did_delay.pvalues[term]
        b_r, p_r = did_disrupt.params[term], did_disrupt.pvalues[term]
        print(f"  {term:42s} | Delta Ritardo: {b_d:+.3f} min (p={p_d:.4f}) | Delta Disruption: {b_r:+.3f}% (p={p_r:.4f})")

    print("\n2/3 Estrazione dataset Survival Analysis (riassorbimento ritardi >= 10 min)...")
    # Prendiamo corse con ritardo >= 10 min alla prima fermata lombarda registrata e seguiamo le fermate successive
    surv_df = con.execute("""
        WITH lomb_seq AS (
            SELECT
                e.run_id,
                r.service_date,
                r.category,
                r.is_trenord,
                ROW_NUMBER() OVER (PARTITION BY e.run_id ORDER BY e.stop_sequence) AS l_idx,
                COALESCE(e.dep_delay_min, e.arr_delay_min) AS delay_min,
                e.stop_status
            FROM stop_events e
            JOIN train_runs r ON e.run_id = r.run_id
            JOIN stations s ON e.station_id = s.station_id
            WHERE s.is_lombardy_net = TRUE
              AND e.is_anomaly = FALSE
              AND e.stop_status IN ('regular', 'cancelled')
        ),
        delayed_starts AS (
            SELECT
                run_id,
                service_date,
                category,
                is_trenord,
                delay_min AS init_delay
            FROM lomb_seq
            WHERE l_idx = 1 AND delay_min >= 10 AND stop_status = 'regular'
        ),
        subsequent AS (
            SELECT
                ds.run_id,
                ds.service_date,
                CASE
                    WHEN ds.category IN ('FR', 'FA', 'FB', 'IC', 'ICN', 'EC', 'EN') THEN 'Lunga_Percorrenza'
                    WHEN ds.is_trenord THEN 'Trenord'
                    ELSE 'Regionale_Confine'
                END AS service_group,
                CASE
                    WHEN ds.init_delay >= 30 THEN 'Severo_30m+'
                    WHEN ds.init_delay >= 20 THEN 'Alto_20_29m'
                    ELSE 'Moderato_10_19m'
                END AS severity_group,
                ds.init_delay,
                MAX(ls.l_idx) - 1 AS max_steps,
                MIN(CASE WHEN ls.l_idx > 1 AND ls.stop_status = 'regular' AND ls.delay_min <= 5 THEN ls.l_idx - 1 END) AS recovery_step
            FROM delayed_starts ds
            JOIN lomb_seq ls ON ds.run_id = ls.run_id
            GROUP BY 1, 2, 3, 4, 5
            HAVING MAX(ls.l_idx) >= 3
        ),
        notices_day AS (
            SELECT DISTINCT notice_date, 1 AS has_infra_or_weather_notice
            FROM rfi_notices
            WHERE is_lombardy_relevant = TRUE
              AND event_category IN ('guasto_infrastruttura', 'maltempo', 'investimento')
        )
        SELECT
            s.service_group,
            s.severity_group,
            s.init_delay,
            CASE WHEN s.service_date BETWEEN DATE '2026-02-06' AND DATE '2026-02-22' THEN 1 ELSE 0 END AS is_olympics,
            COALESCE(nd.has_infra_or_weather_notice, 0) AS has_major_notice,
            COALESCE(s.recovery_step, s.max_steps) AS duration_stops,
            CASE WHEN s.recovery_step IS NOT NULL THEN 1 ELSE 0 END AS event_recovered
        FROM subsequent s
        LEFT JOIN notices_day nd ON s.service_date = nd.notice_date
    """).fetchdf()

    surv_df["service_group"] = surv_df["service_group"].astype(str)
    surv_df["severity_group"] = surv_df["severity_group"].astype(str)

    km_service = fit_kaplan_meier(surv_df, "service_group")
    km_service["dimension"] = "service_group"
    km_severity = fit_kaplan_meier(surv_df, "severity_group")
    km_severity["dimension"] = "severity_group"
    km_all = pd.concat([km_service, km_severity], ignore_index=True)

    con.register("tmp_km", pa.Table.from_pandas(km_all, preserve_index=False))
    con.execute("CREATE OR REPLACE TABLE agg_survival_km AS SELECT * FROM tmp_km")
    con.unregister("tmp_km")

    print(f"Corse analizzate nella Survival Analysis: {len(surv_df):,} (tasso recupero entro capolinea: {surv_df['event_recovered'].mean()*100:.1f}%)")
    print("\n=== CURVA KAPLAN-MEIER: Probabilita che il ritardo >= 10m persista dopo K fermate ===")
    piv = km_service[km_service["stop_step"].isin([0, 2, 4, 6, 8, 10, 12])].pivot(
        index="stop_step", columns="group_name", values="survival_prob"
    )
    print(piv.to_string())

    print("\n3/3 Stima Hazard Ratios (Cox PH / Discrete-Time Complementary Log-Log)...")
    # Modello Hazard su campione stratificato (fino a 80k corse) per velocita e stabilita numerica
    sample_cox = surv_df.sample(n=min(80000, len(surv_df)), random_state=42).copy()
    sample_cox["is_trenord_bin"] = (sample_cox["service_group"] == "Trenord").astype(int)
    sample_cox["is_lp_bin"] = (sample_cox["service_group"] == "Lunga_Percorrenza").astype(int)

    from lifelines import CoxPHFitter
    cox_cols = ["duration_stops", "event_recovered", "init_delay", "is_trenord_bin", "is_lp_bin", "is_olympics", "has_major_notice"]
    cph = CoxPHFitter()
    cph.fit(sample_cox[cox_cols], duration_col="duration_stops", event_col="event_recovered")
    cox_res = cph.summary[["coef", "exp(coef)", "se(coef)", "p"]].reset_index().rename(columns={"index": "covariate", "exp(coef)": "hazard_ratio", "se(coef)": "se_coef", "p": "p_value"}).round(4)

    con.register("tmp_cox", pa.Table.from_pandas(cox_res, preserve_index=False))
    con.execute("CREATE OR REPLACE TABLE agg_survival_cox AS SELECT * FROM tmp_cox")
    con.unregister("tmp_cox")
    con.execute("CHECKPOINT")

    print("\n=== COX PROPORTIONAL HAZARDS (HR > 1 = recupero piu rapido; HR < 1 = ritardo piu persistente) ===")
    print(cox_res.to_string(index=False))

    con.close()


if __name__ == "__main__":
    main()
