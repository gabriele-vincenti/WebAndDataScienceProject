from pathlib import Path
import duckdb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow as pa
import statsmodels.formula.api as smf

DB_PATH = Path("data/lombardy_rail.duckdb")
FIG_DIR = Path("reports/figures")
TAB_DIR = Path("reports/tables")

plt.rcParams.update({
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
})


def save_fig(fig, stem: str):
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{stem}.png", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(DB_PATH))

    print("1/3 Stima regressione impatto avvisi RFI/TI (agg_notices_impact)...")
    daily_df = con.execute("""
        WITH notice_flags AS (
            SELECT
                notice_date,
                MAX(CASE WHEN event_category = 'sciopero' THEN 1 ELSE 0 END) AS has_sciopero,
                MAX(CASE WHEN event_category = 'guasto_infrastruttura' THEN 1 ELSE 0 END) AS has_guasto,
                MAX(CASE WHEN event_category = 'investimento' THEN 1 ELSE 0 END) AS has_investimento,
                MAX(CASE WHEN event_category = 'maltempo' THEN 1 ELSE 0 END) AS has_maltempo,
                MAX(CASE WHEN event_category = 'forze_ordine_emergenza' THEN 1 ELSE 0 END) AS has_forze_ordine,
                MAX(CASE WHEN event_category = 'lavori' THEN 1 ELSE 0 END) AS has_lavori
            FROM rfi_notices
            WHERE is_lombardy_relevant = TRUE
            GROUP BY 1
        )
        SELECT
            k.service_date,
            STRFTIME(k.service_date, '%Y-%m') AS ym,
            CAST(k.is_weekend AS INT) AS is_weekend,
            k.mean_arr_delay_min,
            k.disruption_pct,
            ROUND(100.0 * (k.cancelled_runs + k.part_cancelled_runs) / NULLIF(k.total_runs, 0), 3) AS cancel_pct,
            COALESCE(n.has_sciopero, 0) AS has_sciopero,
            COALESCE(n.has_guasto, 0) AS has_guasto,
            COALESCE(n.has_investimento, 0) AS has_investimento,
            COALESCE(n.has_maltempo, 0) AS has_maltempo,
            COALESCE(n.has_forze_ordine, 0) AS has_forze_ordine,
            COALESCE(n.has_lavori, 0) AS has_lavori
        FROM agg_daily_kpis k
        LEFT JOIN notice_flags n ON k.service_date = n.notice_date
        WHERE k.has_data_gap = FALSE
        ORDER BY k.service_date
    """).fetchdf()

    daily_df["ym"] = daily_df["ym"].astype(str)

    formula_rhs = "has_sciopero + has_guasto + has_investimento + has_maltempo + has_forze_ordine + has_lavori + is_weekend + C(ym)"
    m_delay = smf.ols(f"mean_arr_delay_min ~ {formula_rhs}", data=daily_df).fit(cov_type="HC3")
    m_disr = smf.ols(f"disruption_pct ~ {formula_rhs}", data=daily_df).fit(cov_type="HC3")
    m_canc = smf.ols(f"cancel_pct ~ {formula_rhs}", data=daily_df).fit(cov_type="HC3")

    labels_map = [
        ("has_sciopero", "Sciopero ferroviario"),
        ("has_investimento", "Investimento / Autorità giudiziaria"),
        ("has_maltempo", "Maltempo / Allerta meteo"),
        ("has_guasto", "Guasto infrastruttura / RFI"),
        ("has_forze_ordine", "Forze dell'ordine / Emergenza bordo"),
        ("has_lavori", "Lavori / Cantieri programmati"),
        ("is_weekend", "Giorno festivo / Weekend"),
    ]

    impact_rows = []
    for var, label in labels_map:
        days_active = int(daily_df[var].sum())
        impact_rows.append({
            "event_type": label,
            "days_active": days_active,
            "delta_delay_min": round(float(m_delay.params[var]), 3),
            "delay_se": round(float(m_delay.bse[var]), 3),
            "delay_p": round(float(m_delay.pvalues[var]), 4),
            "delta_disruption_pct": round(float(m_disr.params[var]), 3),
            "disruption_p": round(float(m_disr.pvalues[var]), 4),
            "delta_cancel_pct": round(float(m_canc.params[var]), 3),
            "cancel_p": round(float(m_canc.pvalues[var]), 4),
        })

    impact_df = pd.DataFrame(impact_rows)
    con.register("tmp_imp", pa.Table.from_pandas(impact_df, preserve_index=False))
    con.execute("CREATE OR REPLACE TABLE agg_notices_impact AS SELECT * FROM tmp_imp")
    con.unregister("tmp_imp")
    con.execute("CHECKPOINT")

    print("\n=== IMPATTO MARGINALE GIORNALIERO AVVISI RFI/TI (OLS con SE robusti HC3 + FE mese) ===")
    print(impact_df.to_string(index=False))

    print("\n2/3 Esportazione grafici ad alta risoluzione (reports/figures/)...")
    # FIG 1: Serie storica 7-day rolling + Impatto marginale cause
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.35, 1]})
    dates = pd.to_datetime(daily_df["service_date"])
    roll_delay = daily_df["mean_arr_delay_min"].rolling(7, min_periods=1).mean()
    ax1.plot(dates, daily_df["mean_arr_delay_min"], color="#94a3b8", alpha=0.35, lw=0.8, label="Giornaliero")
    ax1.plot(dates, roll_delay, color="#0284c7", lw=2.0, label="Media mobile 7 giorni")
    ax1.axvspan(pd.Timestamp("2026-02-06"), pd.Timestamp("2026-02-22"), color="#22c55e", alpha=0.18, label="Olimpiadi 2026")
    ax1.axvspan(pd.Timestamp("2026-03-06"), pd.Timestamp("2026-03-15"), color="#10b981", alpha=0.18, label="Paralimpiadi 2026")
    ax1.set_title("A. Ritardo Medio Giornaliero in Lombardia (Nov 2025 – Nov 2026)")
    ax1.set_ylabel("Ritardo medio all'arrivo (min)")
    ax1.legend(frameon=False, fontsize=8.5)

    sub_imp = impact_df[impact_df["event_type"] != "Giorno festivo / Weekend"].iloc[::-1]
    colors_bar = ["#ef4444" if p < 0.05 else "#94a3b8" for p in sub_imp["delay_p"]]
    ax2.barh(sub_imp["event_type"], sub_imp["delta_delay_min"], xerr=1.96 * sub_imp["delay_se"],
             color=colors_bar, capsize=3, alpha=0.9)
    ax2.axvline(0, color="#334155", lw=1)
    ax2.set_title("B. Effetto Marginale sul Ritardo Medio (IC 95%)")
    ax2.set_xlabel("Delta ritardo medio (min/giorno)")
    save_fig(fig, "fig1_daily_trend_and_causes")

    # FIG 2: Top 12 Tratte Amplificatrici & Top 12 Nodi PageRank
    top_edges = con.execute("""
        SELECT from_station || ' → ' || to_station AS edge_label, daily_delay_min_added, mean_delta_delay
        FROM agg_edge_propagation
        ORDER BY daily_delay_min_added DESC
        LIMIT 12
    """).fetchdf().iloc[::-1]

    top_nodes = con.execute("""
        SELECT canonical_name, pagerank_delay_risk * 1000 AS pr_milli, avg_dwell_delta
        FROM agg_node_propagation
        ORDER BY pagerank_delay_risk DESC
        LIMIT 12
    """).fetchdf().iloc[::-1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    ax1.barh(top_edges["edge_label"], top_edges["daily_delay_min_added"], color="#ea580c")
    ax1.set_title("A. Top 12 Tratte per Ritardo Cumulato Generato")
    ax1.set_xlabel("Minuti di ritardo aggiunti / giorno")
    ax1.tick_params(axis="y", labelsize=8.5)

    ax2.barh(top_nodes["canonical_name"], top_nodes["pr_milli"], color="#2563eb")
    ax2.set_title("B. Top 12 Nodi Critici (PageRank Rischio x1000)")
    ax2.set_xlabel("PageRank pesato sul ritardo propagato (x1000)")
    ax2.tick_params(axis="y", labelsize=8.5)
    save_fig(fig, "fig2_network_bottlenecks")

    # FIG 3: Olimpiadi Milano Cortina 2026 DiD
    did_df = con.execute("SELECT * FROM agg_olympics_did ORDER BY period, corridor_group").fetchdf()
    periods = ["1_Pre_Olympics", "2_Olympics", "3_Paralympics", "4_Post_Olympics"]
    p_labels = ["Pre-Olimpiadi\n(Nov–5 Feb)", "Olimpiadi\n(6–22 Feb)", "Paralimpiadi\n(6–15 Mar)", "Post-Olimpiadi\n(16 Mar–Nov)"]
    oly_vals = [did_df[(did_df["period"] == p) & (did_df["corridor_group"] == "Olympic_Corridors")]["mean_arr_delay"].values[0] for p in periods]
    ctrl_vals = [did_df[(did_df["period"] == p) & (did_df["corridor_group"] == "Control_Commuter")]["mean_arr_delay"].values[0] for p in periods]

    x = np.arange(len(periods))
    w = 0.36
    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    b1 = ax.bar(x - w / 2, oly_vals, width=w, label="Corridoi Olimpici (Valtellina + Malpensa)", color="#16a34a")
    b2 = ax.bar(x + w / 2, ctrl_vals, width=w, label="Corridoi Pendolari Controllo", color="#64748b")
    ax.bar_label(b1, fmt="%.2f", padding=3, fontsize=8.5)
    ax.bar_label(b2, fmt="%.2f", padding=3, fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(p_labels)
    ax.set_ylim(0, max(ctrl_vals) * 1.22)
    ax.set_ylabel("Ritardo medio all'arrivo (min)")
    ax.set_title("Quasi-Esperimento Milano Cortina 2026: Corridoi Olimpici vs Controllo")
    ax.legend(frameon=False)
    save_fig(fig, "fig3_olympics_did")

    # FIG 4: Curve di Sopravvivenza Kaplan-Meier
    km_df = con.execute("SELECT * FROM agg_survival_km WHERE dimension = 'service_group' AND stop_step <= 15 ORDER BY group_name, stop_step").fetchdf()
    palette = {"Trenord": "#dc2626", "Lunga_Percorrenza": "#0284c7", "Regionale_Confine": "#16a34a"}
    labels_km = {"Trenord": "Trenord (S / R / RE / MXP)", "Lunga_Percorrenza": "Lunga Percorrenza (FR / IC / EC)", "Regionale_Confine": "Regionale di Confine"}

    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    for grp, gdf in km_df.groupby("group_name"):
        c = palette.get(grp, "#334155")
        ax.step(gdf["stop_step"], gdf["survival_prob"], where="post", lw=2.2, color=c, label=labels_km.get(grp, grp))
        ax.fill_between(gdf["stop_step"], gdf["ci_lower"], gdf["ci_upper"], step="post", color=c, alpha=0.14)
    ax.set_xlabel("Fermate successive all'ingresso in Lombardia con ritardo >= 10 min")
    ax.set_ylabel("Probabilità che il ritardo persista (> 5 min)")
    ax.set_title("Curva di Sopravvivenza Kaplan-Meier del Ritardo (N = 51.758 corse)")
    ax.set_ylim(0, 1.03)
    ax.set_xlim(0, 15)
    ax.legend(frameon=False)
    save_fig(fig, "fig4_survival_kaplan_meier")

    print("3/3 Esportazione tabelle Markdown e LaTeX (reports/tables/)...")
    cox_df = con.execute("SELECT * FROM agg_survival_cox").fetchdf()
    nodes_t = con.execute("""
        SELECT canonical_name, total_stop_events, avg_arr_delay, avg_dwell_delta, pct_cancelled_stops,
               ROUND(betweenness_centrality, 4) AS betweenness, ROUND(pagerank_delay_risk, 5) AS pagerank
        FROM agg_node_propagation
        ORDER BY pagerank_delay_risk DESC
        LIMIT 10
    """).fetchdf()

    md_parts = [
        "# Tabelle Risultati — Lombardy Rail Delays\n",
        "## 1. Top 10 Nodi Critici della Rete Lombarda\n" + nodes_t.to_markdown(index=False),
        "\n## 2. Impatto Olimpiadi Milano Cortina 2026 (DiD)\n" + did_df.to_markdown(index=False),
        "\n## 3. Modello Cox Proportional Hazards (Riassorbimento Ritardi)\n" + cox_df.to_markdown(index=False),
        "\n## 4. Impatto Marginale Avvisi RFI/TI (OLS HC3)\n" + impact_df.to_markdown(index=False),
    ]
    (TAB_DIR / "tables_summary.md").write_text("\n\n".join(md_parts) + "\n", encoding="utf-8")

    tex_parts = [
        "% Tabelle LaTeX generate automaticamente da 03_notices_impact_and_exports.py\n",
        "% 1. Top 10 Nodi Critici\n" + nodes_t.to_latex(index=False, float_format="%.4f"),
        "\n% 2. Impatto Olimpiadi 2026\n" + did_df.to_latex(index=False, float_format="%.2f"),
        "\n% 3. Cox Proportional Hazards\n" + cox_df.to_latex(index=False, float_format="%.4f"),
        "\n% 4. Impatto Marginale Avvisi RFI/TI\n" + impact_df.to_latex(index=False, float_format="%.3f"),
    ]
    (TAB_DIR / "tables_summary.tex").write_text("\n\n".join(tex_parts) + "\n", encoding="utf-8")

    print("Esportati 4 grafici (PNG + SVG) in reports/figures/ e tabelle in reports/tables/.")
    con.close()


if __name__ == "__main__":
    main()
