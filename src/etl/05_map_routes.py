import duckdb

DB_PATH = "data/lombardy_rail.duckdb"
con = duckdb.connect(DB_PATH)

# Reset mapping precedente
con.execute("UPDATE train_runs SET is_trenord = FALSE, route_id = NULL")

# 1. Estrai il numero treno puro da gtfs_train_routes (es. "RE_11 - 2153" -> "2153")
con.execute("""
    CREATE OR REPLACE TEMP TABLE clean_gtfs_map AS
    SELECT DISTINCT
        TRIM(REGEXP_EXTRACT(g.train_number, '(\\d+)\\s*$', 1)) AS clean_num,
        g.route_id,
        so.station_id AS gtfs_orig_id,
        sd.station_id AS gtfs_dest_id
    FROM gtfs_train_routes g
    LEFT JOIN stations so ON g.origin_stop_id = so.gtfs_stop_id
    LEFT JOIN stations sd ON g.dest_stop_id = sd.gtfs_stop_id
    WHERE TRIM(REGEXP_EXTRACT(g.train_number, '(\\d+)\\s*$', 1)) <> ''
""")

# Calcola quota fermate lombarde per ogni run_id (evita collisioni su numeri treno extra-regionali)
con.execute("""
    CREATE OR REPLACE TEMP TABLE run_lomb_share AS
    SELECT
        e.run_id,
        COUNT(*) AS total_stops,
        SUM(CASE WHEN s.is_lombardy_net THEN 1 ELSE 0 END) AS lomb_stops
    FROM stop_events e
    JOIN stations s ON e.station_id = s.station_id
    GROUP BY 1
""")

# Categorie escluse (lunga percorrenza / non Trenord)
NON_TN_FILTER = """
    COALESCE(r.category, '') NOT IN ('FR', 'FA', 'FB', 'IC', 'ICN', 'EC', 'EN', 'ES', 'EXP', 'NCL', 'INV')
    AND COALESCE(r.subcategory, '') NOT IN ('FR', 'FA', 'FB')
"""

# Step A: Match esatto numero treno + origine o destinazione GTFS
con.execute(f"""
    WITH matched_a AS (
        SELECT DISTINCT ON (r.run_id)
            r.run_id,
            m.route_id
        FROM train_runs r
        JOIN clean_gtfs_map m ON r.train_number = m.clean_num
        WHERE {NON_TN_FILTER}
          AND (
              (r.origin_station_id IS NOT NULL AND r.origin_station_id = m.gtfs_orig_id)
              OR (r.dest_station_id IS NOT NULL AND r.dest_station_id = m.gtfs_dest_id)
          )
        ORDER BY r.run_id, m.route_id
    )
    UPDATE train_runs r
    SET is_trenord = TRUE, route_id = matched_a.route_id
    FROM matched_a
    WHERE r.run_id = matched_a.run_id
""")

# Step B: Match per numero treno sulle corse rimanenti con >= 50% fermate in Lombardia
con.execute(f"""
    WITH matched_b AS (
        SELECT DISTINCT ON (r.run_id)
            r.run_id,
            m.route_id
        FROM train_runs r
        JOIN clean_gtfs_map m ON r.train_number = m.clean_num
        JOIN run_lomb_share ls ON r.run_id = ls.run_id
        WHERE r.route_id IS NULL
          AND {NON_TN_FILTER}
          AND ls.total_stops > 0
          AND (1.0 * ls.lomb_stops / ls.total_stops) >= 0.5
        ORDER BY r.run_id, m.route_id
    )
    UPDATE train_runs r
    SET is_trenord = TRUE, route_id = matched_b.route_id
    FROM matched_b
    WHERE r.run_id = matched_b.run_id
""")

# Step C: Fallback su coppia (Origine, Destinazione) univoca nel GTFS per treni >= 80% lombardi
con.execute("""
    CREATE OR REPLACE TEMP TABLE unique_od_routes AS
    SELECT
        gtfs_orig_id,
        gtfs_dest_id,
        MIN(route_id) AS route_id
    FROM clean_gtfs_map
    WHERE gtfs_orig_id IS NOT NULL AND gtfs_dest_id IS NOT NULL
    GROUP BY 1, 2
    HAVING COUNT(DISTINCT route_id) = 1
""")

con.execute(f"""
    UPDATE train_runs r
    SET is_trenord = TRUE, route_id = u.route_id
    FROM unique_od_routes u, run_lomb_share ls
    WHERE r.route_id IS NULL
      AND r.run_id = ls.run_id
      AND {NON_TN_FILTER}
      AND r.origin_station_id = u.gtfs_orig_id
      AND r.dest_station_id = u.gtfs_dest_id
      AND ls.total_stops > 0
      AND (1.0 * ls.lomb_stops / ls.total_stops) >= 0.8
""")

con.execute("CHECKPOINT")

print("=== TOP 15 DIRETTRICI TRENORD MAPPATE ===")
print(con.execute("""
    SELECT
        r.route_id,
        rt.route_long_name,
        rt.service_type,
        COUNT(*) AS n_runs,
        ROUND(AVG(r.arr_delay_min), 2) AS avg_arr_delay
    FROM train_runs r
    JOIN routes rt ON r.route_id = rt.route_id
    WHERE r.is_trenord = TRUE
    GROUP BY 1, 2, 3
    ORDER BY 4 DESC
    LIMIT 15
""").fetchdf().to_string(index=False))

con.close()
