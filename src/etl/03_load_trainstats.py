import csv
import hashlib
import json
import re
import zipfile
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import duckdb
import pyarrow as pa
from tqdm import tqdm

DB_PATH = Path("data/lombardy_rail.duckdb")
RAW_DIR = Path("data/raw/trainstats_json")
MAP_CSV = Path("data/mappings/station_map.csv")
ROME_TZ = ZoneInfo("Europe/Rome")

BATCH_DAYS = 25

LOMBARDY_KEYWORDS = [
    "milano", "lombardia", "trenord", "passante", "rogoredo", "bovisa", "garibaldi",
    "lambrate", "cadorna", "monza", "bergamo", "brescia", "como", "lecco", "varese",
    "pavia", "cremona", "mantova", "lodi", "sondrio", "tirano", "malpensa", "saronno",
    "treviglio", "gallarate", "chiasso", "desenzano", "voghera", "codogno", "piadena",
    "mortara", "colico", "carnate", "seregno", "busto arsizio", "legnano", "rho",
    "pioltello", "melegnano", "melzo", "abbiategrasso", "vigevano", "rovato", "iseo",
    "edolo", "chiavenna", "luino", "laveno", "erba", "asso", "novara", "piacenza",
    "verona", "palazzolo", "albairate", "sesto san giovanni", "segrate",
]
LOMBARDY_RE = re.compile(r"\b(" + "|".join(re.escape(k) for k in set(LOMBARDY_KEYWORDS)) + r")\b", re.I)
LINE_RE = re.compile(r"(?:Linea\s+[A-Za-zÀ-ÿ0-9\s\-–]{3,45}|\b(?:S|RE|R)\d{1,2}\b)", re.I)

NOTICE_RULES = [
    ("sciopero", re.compile(r"\b(sciopero|agitazione sindacale|astensione dal lavoro)\b", re.I)),
    ("investimento", re.compile(r"\b(investimento|autorit[aà] giudiziaria|accertamenti dell['’]autorit)\b", re.I)),
    ("maltempo", re.compile(r"\b(maltempo|allerta meteo|danni da maltempo|neve|ghiaccio|vento forte|esondazione|frana)\b", re.I)),
    ("forze_ordine_emergenza", re.compile(r"\b(forze dell['’]ordine|malore|assistenza medica|persone non autorizzate|atti vandalici|incendio)\b", re.I)),
    ("guasto_infrastruttura", re.compile(r"\b(guasto|inconveniente tecnico|linea elettrica|scambio|passaggio a livello|segnalamento|tecnici di? rfi|mancanza di tensione)\b", re.I)),
    ("lavori", re.compile(r"\b(lavori|potenziamento infrastrutturale|manutenzione|interruzione programmata|bus sostitutivi)\b", re.I)),
]


def parse_delay(val):
    if val is None:
        return None
    s = str(val).strip()
    if s and (s.isdigit() or (s[0] == "-" and s[1:].isdigit())):
        n = int(s)
        return max(-32768, min(32767, n))
    return None


def ts_to_dt(ts):
    if not ts:
        return None
    try:
        iv = int(ts)
        if iv <= 0 or iv > 4102444800:
            return None
        return datetime.fromtimestamp(iv, tz=timezone.utc)
    except (ValueError, TypeError, OSError):
        return None


def parse_notice_dt(date_str: str, fallback_date: date):
    s = (date_str or "").strip()
    for fmt in ("%H:%M %d/%m/%Y", "%d/%m/%Y %H:%M", "%d/%m/%Y"):
        try:
            dt = datetime.strptime(s, fmt)
            return dt.replace(tzinfo=ROME_TZ).astimezone(timezone.utc)
        except ValueError:
            continue
    return datetime(fallback_date.year, fallback_date.month, fallback_date.day, tzinfo=ROME_TZ).astimezone(timezone.utc)


def classify_notice(title: str, body: str):
    text = f"{title}\n{body}"
    cat = "altro"
    for label, pat in NOTICE_RULES:
        if pat.search(text):
            cat = label
            break
    is_lomb = bool(LOMBARDY_RE.search(text))
    lines = sorted({m.group(0).strip(" :-–,.") for m in LINE_RE.finditer(title)})[:10]
    return cat, is_lomb, lines


RUNS_SCHEMA = pa.schema([
    ("run_id", pa.int64()),
    ("service_date", pa.date32()),
    ("source_run_id", pa.string()),
    ("train_number", pa.string()),
    ("category", pa.string()),
    ("subcategory", pa.string()),
    ("is_trenord", pa.bool_()),
    ("route_id", pa.string()),
    ("origin_station_id", pa.int32()),
    ("dest_station_id", pa.int32()),
    ("sched_dep", pa.timestamp("us", tz="UTC")),
    ("sched_arr", pa.timestamp("us", tz="UTC")),
    ("dep_delay_min", pa.int16()),
    ("arr_delay_min", pa.int16()),
    ("run_status", pa.string()),
    ("raw_provisions", pa.string()),
])

STOPS_SCHEMA = pa.schema([
    ("run_id", pa.int64()),
    ("service_date", pa.date32()),
    ("stop_sequence", pa.int16()),
    ("station_id", pa.int32()),
    ("sched_arr", pa.timestamp("us", tz="UTC")),
    ("actual_arr", pa.timestamp("us", tz="UTC")),
    ("arr_delay_min", pa.int16()),
    ("sched_dep", pa.timestamp("us", tz="UTC")),
    ("actual_dep", pa.timestamp("us", tz="UTC")),
    ("dep_delay_min", pa.int16()),
    ("planned_platform", pa.string()),
    ("actual_platform", pa.string()),
    ("stop_status", pa.string()),
    ("is_anomaly", pa.bool_()),
])

NOTICES_SCHEMA = pa.schema([
    ("notice_id", pa.int64()),
    ("notice_date", pa.date32()),
    ("published_at", pa.timestamp("us", tz="UTC")),
    ("source", pa.string()),
    ("title", pa.string()),
    ("body", pa.string()),
    ("url", pa.string()),
    ("event_category", pa.string()),
    ("is_lombardy_relevant", pa.bool_()),
    ("affected_lines", pa.list_(pa.string())),
    ("text_hash", pa.string()),
])


def flush_batches(con, runs_buf, stops_buf, notices_buf):
    if runs_buf:
        tbl = pa.Table.from_pylist(runs_buf, schema=RUNS_SCHEMA)
        con.register("tmp_runs", tbl)
        con.execute("INSERT INTO train_runs SELECT * FROM tmp_runs")
        con.unregister("tmp_runs")
        runs_buf.clear()
    if stops_buf:
        tbl = pa.Table.from_pylist(stops_buf, schema=STOPS_SCHEMA)
        con.register("tmp_stops", tbl)
        con.execute("INSERT INTO stop_events SELECT * FROM tmp_stops")
        con.unregister("tmp_stops")
        stops_buf.clear()
    if notices_buf:
        tbl = pa.Table.from_pylist(notices_buf, schema=NOTICES_SCHEMA)
        con.register("tmp_notices", tbl)
        con.execute("INSERT INTO rfi_notices SELECT * FROM tmp_notices")
        con.unregister("tmp_notices")
        notices_buf.clear()


def main():
    lomb_map = {}
    with MAP_CSV.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            lomb_map[row["trainstats_name"].strip().upper()] = int(row["station_id"])

    con = duckdb.connect(str(DB_PATH))

    con.execute("DELETE FROM stop_events")
    con.execute("DELETE FROM train_runs")
    con.execute("DELETE FROM rfi_notices")
    con.execute("DELETE FROM daily_ingestion_quality")
    con.execute("DELETE FROM stations WHERE is_lombardy_net = FALSE")

    station_to_gtfs = {}
    existing_canonical_upper = set()
    max_station_id = 0
    for sid, gstop, cname in con.execute(
        "SELECT station_id, gtfs_stop_id, canonical_name FROM stations"
    ).fetchall():
        max_station_id = max(max_station_id, sid)
        existing_canonical_upper.add(cname.upper())
        if gstop:
            station_to_gtfs[sid] = gstop

    gtfs_routes_by_train = defaultdict(list)
    for tnum, rid, orig_g, dest_g in con.execute(
        "SELECT train_number, route_id, origin_stop_id, dest_stop_id FROM gtfs_train_routes"
    ).fetchall():
        gtfs_routes_by_train[tnum].append((rid, orig_g, dest_g))

    ext_station_map = {}
    new_ext_stations = []

    def get_station_id(raw_name: str):
        nonlocal max_station_id
        if not raw_name:
            return None
        key = raw_name.strip().upper()
        if not key:
            return None
        if key in lomb_map:
            return lomb_map[key]
        if key in ext_station_map:
            return ext_station_map[key]
        max_station_id += 1
        cname = raw_name.strip()
        if cname.upper() in existing_canonical_upper:
            cname = f"{cname} (EXT-{max_station_id})"
        existing_canonical_upper.add(cname.upper())
        ext_station_map[key] = max_station_id
        new_ext_stations.append((max_station_id, None, cname, None, None, False))
        return max_station_id

    def resolve_route(train_num: str, orig_sid, dest_sid, cat: str, sub: str, lomb_stops: int, total_stops: int):
        if sub in ("FR", "FA", "FB") or cat in ("IC", "ICN", "EC", "EN", "ES"):
            return False, None
        candidates = gtfs_routes_by_train.get(train_num)
        if not candidates:
            return False, None
        orig_g = station_to_gtfs.get(orig_sid)
        dest_g = station_to_gtfs.get(dest_sid)
        for rid, cg_o, cg_d in candidates:
            if (orig_g and orig_g == cg_o) or (dest_g and dest_g == cg_d):
                return True, rid
        if total_stops > 0 and (lomb_stops / total_stops) >= 0.5:
            return True, candidates[0][0]
        return False, None

    zip_files = sorted(RAW_DIR.glob("dati_*.zip"))
    print(f"Trovati {len(zip_files)} archivi giornalieri. Avvio ETL...")

    run_id_seq = 0
    notice_id_seq = 0
    seen_notice_hashes = set()

    runs_buf = []
    stops_buf = []
    notices_buf = []
    quality_rows = []
    seen_dates = set()
    corrupted_files = []

    for idx, zp in enumerate(tqdm(zip_files, desc="Caricamento TrainStats"), start=1):
        m = re.search(r"dati_(\d{4})_(\d{2})_(\d{2})\.zip$", zp.name)
        if not m:
            continue
        svc_date = date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        seen_dates.add(svc_date)

        try:
            with zipfile.ZipFile(zp) as z:
                json_names = [n for n in z.namelist() if n.endswith(".json")]
                if not json_names:
                    raise zipfile.BadZipFile("Nessun file .json interno")
                data = json.loads(z.read(json_names[0]))
        except (zipfile.BadZipFile, json.JSONDecodeError, OSError, KeyError) as exc:
            corrupted_files.append((zp.name, str(exc)))
            tqdm.write(f"[WARN] Archivio corrotto/vuoto saltato: {zp.name} ({exc})")
            quality_rows.append((svc_date, None, None, None, 0, 0.0, zp.name, True))
            if idx % BATCH_DAYS == 0:
                flush_batches(con, runs_buf, stops_buf, notices_buf)
            continue

        tz_raw = data.get("timeZone")
        tz_off = int(tz_raw) if isinstance(tz_raw, (int, float)) else None
        riass = data.get("riassunto")
        if not isinstance(riass, dict):
            riass = {}
        trains_circ = riass.get("treniCircolati")
        trains_mon = riass.get("treniMonitorati")
        pct_mon = (trains_mon / trains_circ) if (trains_circ and trains_mon is not None) else None

        for src_key, src_label in (("avvisiRFI", "RFI"), ("avvisiTI", "TI")):
            avv_list = data.get(src_key)
            if not isinstance(avv_list, list):
                continue
            for avv in avv_list:
                if not isinstance(avv, dict):
                    continue
                title = (avv.get("titolo") or "").strip()
                body = (avv.get("corpo") or "").strip()
                if not title and not body:
                    continue
                h = hashlib.sha256(f"{src_label}|{title}|{body}".encode("utf-8")).hexdigest()
                if h in seen_notice_hashes:
                    continue
                seen_notice_hashes.add(h)
                notice_id_seq += 1
                cat, is_lomb, lines = classify_notice(title, body)
                notices_buf.append({
                    "notice_id": notice_id_seq,
                    "notice_date": svc_date,
                    "published_at": parse_notice_dt(avv.get("data"), svc_date),
                    "source": src_label,
                    "title": title,
                    "body": body,
                    "url": (avv.get("link") or "").strip() or None,
                    "event_category": cat,
                    "is_lombardy_relevant": is_lomb,
                    "affected_lines": lines,
                    "text_hash": h,
                })

        lomb_train_count = 0
        seen_run_keys = set()
        treni_list = data.get("treni")
        if not isinstance(treni_list, list):
            treni_list = []

        for t in treni_list:
            if not isinstance(t, dict):
                continue
            stops = t.get("fr")
            if not isinstance(stops, list):
                stops = []
            lomb_stop_count = 0
            for f in stops:
                if isinstance(f, dict):
                    fn = (f.get("n") or "").strip().upper()
                    if fn in lomb_map:
                        lomb_stop_count += 1

            if lomb_stop_count == 0:
                p_up = (t.get("oo") or t.get("p") or "").strip().upper()
                a_up = (t.get("od") or t.get("a") or "").strip().upper()
                if p_up not in lomb_map and a_up not in lomb_map:
                    continue

            source_run_id = str(t.get("_id") or f"{t.get('n')}-{t.get('op')}-{t.get('p')}")
            if source_run_id in seen_run_keys:
                continue
            seen_run_keys.add(source_run_id)

            run_id_seq += 1
            lomb_train_count += 1

            train_num = str(t.get("n") or "").strip()
            cat = (t.get("c") or "").strip() or None
            sub = (t.get("sub") or "").strip() or None
            if not cat and sub:
                cat = sub

            orig_sid = get_station_id(t.get("oo") or t.get("p"))
            dest_sid = get_station_id(t.get("od") or t.get("a"))
            is_tn, route_id = resolve_route(train_num, orig_sid, dest_sid, cat or "", sub or "", lomb_stop_count, len(stops))

            dep_delay = parse_delay(t.get("rp"))
            arr_delay = parse_delay(t.get("ra"))
            pr_txt = (t.get("pr") or "").strip()
            dl_txt = (t.get("dl") or "").strip()
            raw_prov = " | ".join(x for x in (pr_txt, dl_txt) if x) or None

            is_full_cancel = pr_txt.lower() == "soppresso"
            cancelled_stops = 0

            for seq, f in enumerate(stops, start=1):
                if not isinstance(f, dict):
                    continue
                sid = get_station_id(f.get("n"))
                if sid is None:
                    continue
                s_arr = ts_to_dt(f.get("oa"))
                s_dep = ts_to_dt(f.get("op"))
                ra_raw = str(f.get("ra") or "").strip()
                rp_raw = str(f.get("rp") or "").strip()
                a_del = parse_delay(ra_raw)
                d_del = parse_delay(rp_raw)

                if is_full_cancel or ra_raw == "S" or rp_raw == "S":
                    st_status = "cancelled"
                    cancelled_stops += 1
                    a_del, d_del = None, None
                    act_arr, act_dep = None, None
                elif a_del is not None or d_del is not None:
                    st_status = "regular"
                    act_arr = (s_arr + timedelta(minutes=a_del)) if (s_arr and a_del is not None) else None
                    act_dep = (s_dep + timedelta(minutes=d_del)) if (s_dep and d_del is not None) else None
                else:
                    st_status = "unrecorded"
                    act_arr, act_dep = None, None

                anomaly = False
                for d_val in (a_del, d_del):
                    if d_val is not None and (d_val < -30 or d_val > 600):
                        anomaly = True
                if act_arr and act_dep and (act_dep - act_arr).total_seconds() < -300:
                    anomaly = True

                stops_buf.append({
                    "run_id": run_id_seq,
                    "service_date": svc_date,
                    "stop_sequence": seq,
                    "station_id": sid,
                    "sched_arr": s_arr,
                    "actual_arr": act_arr,
                    "arr_delay_min": a_del,
                    "sched_dep": s_dep,
                    "actual_dep": act_dep,
                    "dep_delay_min": d_del,
                    "planned_platform": (str(f["bp"]).strip() if f.get("bp") not in (None, "") else None),
                    "actual_platform": (str(f["br"]).strip() if f.get("br") not in (None, "") else None),
                    "stop_status": st_status,
                    "is_anomaly": anomaly,
                })

            if is_full_cancel or (len(stops) > 0 and cancelled_stops == len(stops)):
                run_status = "cancelled"
            elif dl_txt or cancelled_stops > 0:
                run_status = "partially_cancelled"
            elif arr_delay is not None and arr_delay > 5:
                run_status = "delayed"
            else:
                run_status = "regular"

            runs_buf.append({
                "run_id": run_id_seq,
                "service_date": svc_date,
                "source_run_id": source_run_id,
                "train_number": train_num,
                "category": cat,
                "subcategory": sub,
                "is_trenord": is_tn,
                "route_id": route_id,
                "origin_station_id": orig_sid,
                "dest_station_id": dest_sid,
                "sched_dep": ts_to_dt(t.get("op")),
                "sched_arr": ts_to_dt(t.get("oa")),
                "dep_delay_min": dep_delay,
                "arr_delay_min": arr_delay,
                "run_status": run_status,
                "raw_provisions": raw_prov,
            })

        quality_rows.append((
            svc_date, tz_off, trains_circ, trains_mon, lomb_train_count, pct_mon, zp.name, False
        ))

        if idx % BATCH_DAYS == 0:
            flush_batches(con, runs_buf, stops_buf, notices_buf)

    flush_batches(con, runs_buf, stops_buf, notices_buf)

    if new_ext_stations:
        con.executemany(
            "INSERT INTO stations (station_id, gtfs_stop_id, canonical_name, lat, lon, is_lombardy_net) VALUES (?, ?, ?, ?, ?, ?)",
            new_ext_stations,
        )

    if seen_dates:
        d_cur = min(seen_dates)
        d_max = max(seen_dates)
        while d_cur <= d_max:
            if d_cur not in seen_dates:
                quality_rows.append((d_cur, None, None, None, 0, 0.0, None, True))
            d_cur += timedelta(days=1)

    con.executemany(
        """
        INSERT INTO daily_ingestion_quality (
            service_date, timezone_offset_sec, trains_circulated, trains_monitored,
            trains_lombardy, pct_monitored, source_filename, has_data_gap
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        quality_rows,
    )

    con.execute("""
        WITH weekday_med AS (
            SELECT
                EXTRACT(DOW FROM service_date) AS dow,
                MEDIAN(trains_lombardy) AS med_lomb
            FROM daily_ingestion_quality
            WHERE trains_lombardy > 0
            GROUP BY 1
        ),
        strike_days AS (
            SELECT DISTINCT notice_date
            FROM rfi_notices
            WHERE event_category = 'sciopero' AND is_lombardy_relevant = TRUE
        )
        UPDATE daily_ingestion_quality q
        SET has_data_gap = TRUE
        FROM weekday_med m
        WHERE EXTRACT(DOW FROM q.service_date) = m.dow
          AND q.trains_lombardy < 0.60 * m.med_lomb
          AND q.service_date NOT IN (SELECT notice_date FROM strike_days);
    """)

    con.execute("CHECKPOINT")
    print("\n=== CARICAMENTO COMPLETATO ===")
    if corrupted_files:
        print(f"Archivi corrotti saltati ({len(corrupted_files)}): {corrupted_files}")
    for tbl in ("stations", "routes", "train_runs", "stop_events", "rfi_notices", "daily_ingestion_quality"):
        cnt = con.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
        print(f"  {tbl:25s}: {cnt:,}")
    con.close()


if __name__ == "__main__":
    main()
