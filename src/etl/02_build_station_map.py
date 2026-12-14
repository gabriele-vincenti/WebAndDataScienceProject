import csv
import json
import re
import unicodedata
import zipfile
from pathlib import Path
import duckdb

DB_PATH = Path("data/lombardy_rail.duckdb")
RAW_DIR = Path("data/raw/trainstats_json")
OUT_CSV = Path("data/mappings/station_map.csv")

EXPANSIONS = [
    (r"\bC\.LE\b", "CENTRALE"),
    (r"\bP\.TA\b", "PORTA"),
    (r"\bP\.(?=[A-Z])", "PORTA "),
    (r"\bP\.\s+", "PORTA "),
    (r"\bS\.(?=[A-Z])", "SAN "),
    (r"\bS\.\s+", "SAN "),
    (r"\bSS\.\s*", "SANTI "),
    (r"\bM\.TE\b", "MONTE"),
    (r"\bV\.LE\b", "VIALE"),
    (r"\bSTAZ\.\s*", ""),
    (r"\bF\.S\.?\b", ""),
    (r"\bFS\b", ""),
    (r"\bF\.N\.?\b", "NORD"),
    (r"\bFN\b", "NORD"),
]

# Override verificati: TrainStats (raw uppercase) -> canonical_name GTFS
MANUAL_OVERRIDES = {
    "ALBAIRATE-VERMEZZO": "Albairate",
    "BORGO VAL DI TARO": "Borgo Val Taro",
    "CERIANO LAGHETTO PARCO DELLE GROANE": "Ceriano Laghetto Groane",
    "COMO CAMERLATA (FNM)": "Como Camerlata",
    "CORBETTA-S.STEFANO TICINO": "Corbetta S.Stefano",
    "MALPENSA AEROPORTO TERMINAL 1": "Malpensa Aeroporto T1",
    "MALPENSA AEROPORTO TERMINAL 2": "Malpensa Aeroporto T2",
    "MEDESANO": "Madesano",
    "MILANO PORTA GARIBALDI SOTTERRANEA": "Milano Porta Garibaldi Passante",
    "MILANO TIBALDI UNIVERSITA' BOCCONI": "Milano Tibaldi - Bocconi",
    "PISA/BINARI PISA S.ROSSORE": "Pisa S. Rossore",
    "PONTE S.MARCO-CALCINATO": "Ponte S.Marco",
    "PREGNANA MILANESE": "Pregnana M.",
    "RHO FIERA": "Rho Fiera Milano",
    "VENEGONO SUPERIORE - CASTIGLIONE OLONA": "Venegono Superiore-Castiglione O.",
    "VILLASANTA PARCO": "Villasanta",
}


def norm_name(name: str) -> str:
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode("ascii")
    s = s.upper().strip()
    for pat, repl in EXPANSIONS:
        s = re.sub(pat, repl, s)
    s = re.sub(r"[^A-Z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def main():
    con = duckdb.connect(str(DB_PATH), read_only=True)
    gtfs_rows = con.execute(
        "SELECT station_id, gtfs_stop_id, canonical_name FROM stations WHERE is_lombardy_net = TRUE"
    ).fetchall()
    con.close()

    gtfs_by_norm = {}
    gtfs_by_canonical = {}
    for sid, gstop, cname in gtfs_rows:
        gtfs_by_norm[norm_name(cname)] = (sid, gstop, cname)
        gtfs_by_canonical[cname] = (sid, gstop, cname)

    all_zips = sorted(RAW_DIR.glob("dati_*.zip"))
    step = max(1, len(all_zips) // 24)
    sample_zips = all_zips[::step]

    ts_names = set()
    for zp in sample_zips:
        with zipfile.ZipFile(zp) as z:
            jname = [n for n in z.namelist() if n.endswith(".json")][0]
            data = json.loads(z.read(jname))
        for t in data.get("treni", []):
            for k in ("p", "a", "oo", "od"):
                if t.get(k):
                    ts_names.add(t[k].strip())
            for f in t.get("fr", []):
                if f.get("n"):
                    ts_names.add(f["n"].strip())

    # Assicura che tutti gli override siano inclusi anche se fuori dal campione
    ts_names.update(MANUAL_OVERRIDES.keys())

    rows = []
    matched_gtfs_ids = set()
    for raw_name in sorted(ts_names):
        raw_up = raw_name.upper().strip()
        if raw_up in MANUAL_OVERRIDES:
            target = MANUAL_OVERRIDES[raw_up]
            if target in gtfs_by_canonical:
                sid, gstop, cname = gtfs_by_canonical[target]
                rows.append((raw_name, sid, gstop, cname, 100.0, "manual"))
                matched_gtfs_ids.add(sid)
                continue
        n = norm_name(raw_name)
        if n in gtfs_by_norm:
            sid, gstop, cname = gtfs_by_norm[n]
            rows.append((raw_name, sid, gstop, cname, 100.0, "exact"))
            matched_gtfs_ids.add(sid)

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["trainstats_name", "station_id", "gtfs_stop_id", "canonical_name", "score", "match_type"])
        w.writerows(rows)

    unmatched_gtfs = [
        (gstop, cname) for sid, gstop, cname in gtfs_rows if sid not in matched_gtfs_ids
    ]
    print(f"Salvato {OUT_CSV}: {len(rows)} associazioni pulite (exact={sum(r[5]=='exact' for r in rows)}, manual={sum(r[5]=='manual' for r in rows)}).")
    print(f"Stazioni GTFS coperte: {len(matched_gtfs_ids)} / {len(gtfs_rows)} (non coperte: {len(unmatched_gtfs)}, quasi tutte TILO Svizzera).")


if __name__ == "__main__":
    main()
