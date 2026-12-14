-- 1. Anagrafica stazioni (Lombardia da GTFS + stazioni esterne toccate da IC/FR)
CREATE TABLE IF NOT EXISTS stations (
    station_id        INTEGER PRIMARY KEY,
    gtfs_stop_id      VARCHAR UNIQUE,
    canonical_name    VARCHAR NOT NULL UNIQUE,
    lat               DOUBLE,
    lon               DOUBLE,
    is_lombardy_net   BOOLEAN NOT NULL DEFAULT FALSE
);

-- 2. Direttrici / Linee ferroviarie Trenord (da GTFS routes.txt, route_type = 2)
CREATE TABLE IF NOT EXISTS routes (
    route_id          VARCHAR PRIMARY KEY,
    route_short_name  VARCHAR,
    route_long_name   VARCHAR,
    service_type      VARCHAR
);

-- 3. Mappatura numero treno -> route_id dal GTFS
CREATE TABLE IF NOT EXISTS gtfs_train_routes (
    train_number      VARCHAR NOT NULL,
    route_id          VARCHAR NOT NULL,
    origin_stop_id    VARCHAR,
    dest_stop_id      VARCHAR,
    PRIMARY KEY (train_number, route_id)
);

-- 4. Corse giornaliere (1 riga = 1 treno in una data)
CREATE TABLE IF NOT EXISTS train_runs (
    run_id            BIGINT PRIMARY KEY,
    service_date      DATE NOT NULL,
    source_run_id     VARCHAR NOT NULL,
    train_number      VARCHAR NOT NULL,
    category          VARCHAR,
    subcategory       VARCHAR,
    is_trenord        BOOLEAN NOT NULL DEFAULT FALSE,
    route_id          VARCHAR,
    origin_station_id INTEGER,
    dest_station_id   INTEGER,
    sched_dep         TIMESTAMPTZ,
    sched_arr         TIMESTAMPTZ,
    dep_delay_min     SMALLINT,
    arr_delay_min     SMALLINT,
    run_status        VARCHAR NOT NULL,   -- regular, delayed, partially_cancelled, cancelled
    raw_provisions    VARCHAR
);

-- 5. Eventi a livello di singola fermata (cuore per Grafo e Survival Analysis)
CREATE TABLE IF NOT EXISTS stop_events (
    run_id            BIGINT NOT NULL,
    service_date      DATE NOT NULL,      -- ridondanza voluta: accelera le zonemap DuckDB
    stop_sequence     SMALLINT NOT NULL,
    station_id        INTEGER NOT NULL,
    sched_arr         TIMESTAMPTZ,
    actual_arr        TIMESTAMPTZ,
    arr_delay_min     SMALLINT,
    sched_dep         TIMESTAMPTZ,
    actual_dep        TIMESTAMPTZ,
    dep_delay_min     SMALLINT,
    planned_platform  VARCHAR,
    actual_platform   VARCHAR,
    stop_status       VARCHAR NOT NULL,   -- regular, cancelled, unrecorded
    is_anomaly        BOOLEAN NOT NULL DEFAULT FALSE
);

-- 6. Avvisi RFI e Trenitalia (estratti dai JSON giornalieri)
CREATE TABLE IF NOT EXISTS rfi_notices (
    notice_id            BIGINT PRIMARY KEY,
    notice_date          DATE NOT NULL,
    published_at         TIMESTAMPTZ,
    source               VARCHAR NOT NULL, -- RFI, TI
    title                VARCHAR NOT NULL,
    body                 VARCHAR NOT NULL,
    url                  VARCHAR,
    event_category       VARCHAR,          -- sciopero, investimento, maltempo, guasto_infrastruttura, lavori, altro
    is_lombardy_relevant BOOLEAN NOT NULL DEFAULT FALSE,
    affected_lines       VARCHAR[],
    text_hash            VARCHAR UNIQUE
);

-- 7. Qualità giornaliera della fonte (da blocco "riassunto")
CREATE TABLE IF NOT EXISTS daily_ingestion_quality (
    service_date         DATE PRIMARY KEY,
    timezone_offset_sec  INTEGER,
    trains_circulated    INTEGER,
    trains_monitored     INTEGER,
    trains_lombardy      INTEGER,
    pct_monitored        DOUBLE,
    source_filename      VARCHAR,
    has_data_gap         BOOLEAN NOT NULL DEFAULT FALSE
);