import csv
from collections import defaultdict
from pathlib import Path
import duckdb

DB_PATH = Path("data/lombardy_rail.duckdb")
SCHEMA_PATH = Path("db/schema.sql")
GTFS_DIR = Path("data/raw/gtfs_trenord")


def infer_service_type(short_name: str, long_name: str) -> str:
    s = (short_name or "").upper().strip()
    l = (long_name or "").upper()
    if "MXP" in s or "MALPENSA" in l:
        return "MXP"
    if s.startswith("RE"):
        return "RE"
    if s.startswith("S") and len(s) <= 4 and any(ch.isdigit() for ch in s):
        return "S"
    if s.startswith("R") or s.startswith("D"):
        return "R"
    return "OTHER"


def main():
    # 1. Leggi routes ferroviarie (route_type == '2', esclude bus sostitutivi)
    rail_routes = {}
    with (GTFS_DIR / "routes.txt").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("route_type", "").strip() == "2":
                rid = row["route_id"].strip()
                short_name = row.get("route_short_name", "").strip()
                long_name = row.get("route_long_name", "").strip()
                rail_routes[rid] = (
                    rid,
                    short_name,
                    long_name,
                    infer_service_type(short_name, long_name),
                )

    # 2. Leggi trips ferroviari
    rail_trips = {}
    with (GTFS_DIR / "trips.txt").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            rid = row["route_id"].strip()
            if rid in rail_routes:
                tid = row["trip_id"].strip()
                tnum = row.get("trip_short_name", "").strip()
                rail_trips[tid] = (rid, tnum)

    # 3. Leggi stop_times solo per trip ferroviari -> stazioni + O/D
    rail_stop_ids = set()
    trip_endpoints = defaultdict(lambda: [10**9, None, -1, None])
    with (GTFS_DIR / "stop_times.txt").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            tid = row["trip_id"].strip()
            if tid not in rail_trips:
                continue
            sid = row["stop_id"].strip()
            seq = int(row["stop_sequence"])
            rail_stop_ids.add(sid)
            ep = trip_endpoints[tid]
            if seq < ep[0]:
                ep[0], ep[1] = seq, sid
            if seq > ep[2]:
                ep[2], ep[3] = seq, sid

    train_route_rows = {}
    for tid, (rid, tnum) in rail_trips.items():
        if not tnum or tid not in trip_endpoints:
            continue
        ep = trip_endpoints[tid]
        train_route_rows[(tnum, rid)] = (tnum, rid, ep[1], ep[3])

    # 4. Leggi stops.txt limitato alle stazioni ferroviarie (ID deterministici)
    raw_stops = []
    with (GTFS_DIR / "stops.txt").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            sid = row["stop_id"].strip()
            if sid in rail_stop_ids:
                raw_stops.append(row)

    raw_stops.sort(key=lambda r: r["stop_id"].strip())
    station_rows = []
    seen_names = set()
    collisions = []
    for idx, row in enumerate(raw_stops, start=1):
        sid = row["stop_id"].strip()
        name = row["stop_name"].strip()
        if name.upper() in seen_names:
            collisions.append((sid, name))
            name = f"{name} ({sid})"
        seen_names.add(name.upper())
        lat = float(row["stop_lat"]) if row.get("stop_lat") else None
        lon = float(row["stop_lon"]) if row.get("stop_lon") else None
        station_rows.append((idx, sid, name, lat, lon, True))

    # 5. Inizializza DuckDB e carica le tabelle GTFS (idempotente)
    con = duckdb.connect(str(DB_PATH))
    con.execute(SCHEMA_PATH.read_text(encoding="utf-8"))

    con.execute("BEGIN TRANSACTION")
    con.execute("DELETE FROM gtfs_train_routes")
    con.execute("DELETE FROM routes")
    con.execute("DELETE FROM stations WHERE is_lombardy_net = TRUE")

    con.executemany(
        "INSERT INTO routes (route_id, route_short_name, route_long_name, service_type) VALUES (?, ?, ?, ?)",
        list(rail_routes.values()),
    )
    con.executemany(
        "INSERT INTO stations (station_id, gtfs_stop_id, canonical_name, lat, lon, is_lombardy_net) VALUES (?, ?, ?, ?, ?, ?)",
        station_rows,
    )
    con.executemany(
        "INSERT INTO gtfs_train_routes (train_number, route_id, origin_stop_id, dest_stop_id) VALUES (?, ?, ?, ?)",
        list(train_route_rows.values()),
    )
    con.execute("COMMIT")

    print(f"DB pronto: {DB_PATH}")
    print(f"Routes ferroviarie caricate: {len(rail_routes)}")
    print(f"Stazioni lombarde caricate:  {len(station_rows)} (collisioni nome: {len(collisions)})")
    if collisions:
        print("Collisioni:", collisions)
    print(f"Mappature (train_number, route_id): {len(train_route_rows)}")

    print("\n=== Prime 10 routes caricate ===")
    for r in con.execute("SELECT route_id, route_short_name, service_type, route_long_name FROM routes ORDER BY route_id LIMIT 10").fetchall():
        print(" ", r)
    con.close()


if __name__ == "__main__":
    main()