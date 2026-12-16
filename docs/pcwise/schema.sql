-- PCWISE MVP schema (PostgreSQL / Supabase)
-- See SPEC.md §7 for rationale.

-- ---------- Catalog ----------
CREATE TABLE chipsets (
    id              SERIAL PRIMARY KEY,
    category        TEXT NOT NULL CHECK (category IN ('gpu','cpu','ram','ssd')),
    vendor          TEXT NOT NULL,            -- NVIDIA, AMD, Intel ...
    name            TEXT NOT NULL,            -- 'RTX 5070', 'Ryzen 7 9800X3D'
    launch_date     DATE,
    msrp_usd        NUMERIC(10,2),
    successor_id    INT REFERENCES chipsets(id),
    UNIQUE (category, name)
);

CREATE TABLE products (                       -- SKU
    id              SERIAL PRIMARY KEY,
    category        TEXT NOT NULL CHECK (category IN
                    ('gpu','cpu','mainboard','ram','ssd','psu','case','cooler')),
    chipset_id      INT REFERENCES chipsets(id),
    manufacturer    TEXT NOT NULL,            -- ASUS, MSI, 이엠텍 ...
    model_name      TEXT NOT NULL,
    model_code      TEXT,                     -- 제조사 모델번호
    specs           JSONB NOT NULL DEFAULT '{}'::jsonb,
        -- gpu: {"length_mm":300,"tbp_w":250,"power_conn":"12V-2x6","vram_gb":12}
        -- mainboard: {"socket":"AM5","chipset":"B850","ddr":"DDR5","form":"ATX"}
        -- case: {"forms":["ATX","mATX"],"gpu_max_mm":380,"cooler_max_mm":170}
    is_active       BOOLEAN NOT NULL DEFAULT TRUE,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX ON products (category, chipset_id);

CREATE TABLE search_queries (
    id              SERIAL PRIMARY KEY,
    product_id      INT NOT NULL REFERENCES products(id),
    query           TEXT NOT NULL,
    required_tokens TEXT[] NOT NULL DEFAULT '{}',
    excluded_tokens TEXT[] NOT NULL DEFAULT '{}',
    is_active       BOOLEAN NOT NULL DEFAULT TRUE
);

-- ---------- Collection ----------
CREATE TABLE raw_listings (
    id              BIGSERIAL PRIMARY KEY,
    query_id        INT NOT NULL REFERENCES search_queries(id),
    collected_at    TIMESTAMPTZ NOT NULL,
    source          TEXT NOT NULL DEFAULT 'naver_shopping',
    source_item_id  TEXT,                     -- naver productId
    source_item_type SMALLINT,                -- naver productType
    title           TEXT NOT NULL,
    mall_name       TEXT,
    price_low       INT,
    price_high      INT,
    link            TEXT,
    raw             JSONB NOT NULL
);
CREATE INDEX ON raw_listings (collected_at);
CREATE INDEX ON raw_listings (source, source_item_id);

CREATE TABLE listing_matches (
    raw_listing_id  BIGINT PRIMARY KEY REFERENCES raw_listings(id),
    product_id      INT REFERENCES products(id),
    score           REAL NOT NULL,
    status          TEXT NOT NULL CHECK (status IN ('auto','review','approved','rejected')),
    reviewed_at     TIMESTAMPTZ
);

CREATE TABLE price_snapshots (
    id              BIGSERIAL PRIMARY KEY,
    product_id      INT NOT NULL REFERENCES products(id),
    collected_at    TIMESTAMPTZ NOT NULL,
    price           INT NOT NULL,             -- KRW, 상품가(배송비 제외)
    mall_name       TEXT,
    source_item_id  TEXT,
    is_outlier      BOOLEAN NOT NULL DEFAULT FALSE
);
CREATE INDEX ON price_snapshots (product_id, collected_at);

CREATE TABLE daily_prices (
    product_id      INT NOT NULL REFERENCES products(id),
    d               DATE NOT NULL,
    min_price       INT NOT NULL,
    median_price    INT,
    n_malls         INT,
    PRIMARY KEY (product_id, d)
);

CREATE TABLE chipset_index_daily (
    chipset_id      INT NOT NULL REFERENCES chipsets(id),
    d               DATE NOT NULL,
    index_price     INT NOT NULL,             -- premium-adjusted median, KRW
    n_skus          INT NOT NULL,
    spread          REAL,                     -- (median - min) / median
    PRIMARY KEY (chipset_id, d)
);

-- ---------- Exogenous ----------
CREATE TABLE launch_events (
    id              SERIAL PRIMARY KEY,
    chipset_id      INT REFERENCES chipsets(id),
    event_type      TEXT NOT NULL CHECK (event_type IN
                    ('announce','launch','price_cut','eol','rumor')),
    event_date      DATE NOT NULL,
    confidence      TEXT NOT NULL DEFAULT 'confirmed',
    note            TEXT
);

CREATE TABLE fx_rates (
    d               DATE NOT NULL,
    pair            TEXT NOT NULL,            -- 'USDKRW'
    rate            NUMERIC(10,4) NOT NULL,
    PRIMARY KEY (d, pair)
);

CREATE TABLE market_indicators (
    d               DATE NOT NULL,
    name            TEXT NOT NULL,            -- 'DDR5_16Gb_spot' ...
    value           NUMERIC NOT NULL,
    PRIMARY KEY (d, name)
);

CREATE TABLE benchmarks (
    chipset_id      INT NOT NULL REFERENCES chipsets(id),
    workload        TEXT NOT NULL,            -- 'game_1080p','game_1440p','game_2160p','cpu_game','cpu_multi'
    rel_score       REAL NOT NULL,            -- reference chipset = 100
    source_note     TEXT,
    updated_at      DATE NOT NULL,
    PRIMARY KEY (chipset_id, workload)
);

-- ---------- Forecasting ----------
CREATE TABLE forecasts (
    id              BIGSERIAL PRIMARY KEY,
    chipset_id      INT REFERENCES chipsets(id),
    product_id      INT REFERENCES products(id),
    as_of           DATE NOT NULL,
    horizon_days    SMALLINT NOT NULL,
    model_version   TEXT NOT NULL,
    drop_prob       JSONB,                    -- {"3":0.42,"5":0.25,"10":0.06}
    min_ratio_q     JSONB,                    -- {"0.1":0.93,"0.5":0.98,"0.9":1.0}
    end_ratio_q     JSONB,
    confidence      TEXT CHECK (confidence IN ('high','mid','low','none')),
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    CHECK (chipset_id IS NOT NULL OR product_id IS NOT NULL)
);
CREATE INDEX ON forecasts (chipset_id, as_of);

CREATE TABLE backtest_results (
    id              SERIAL PRIMARY KEY,
    model_version   TEXT NOT NULL,
    chipset_id      INT REFERENCES chipsets(id),   -- NULL = all
    horizon_days    SMALLINT NOT NULL,
    period_start    DATE NOT NULL,
    period_end      DATE NOT NULL,
    brier           REAL,
    brier_skill     REAL,
    pinball         REAL,
    interval_hit    REAL,
    mean_regret_krw REAL,
    baseline_regret_krw REAL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- ---------- Users / builds / alerts ----------
CREATE TABLE builds (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id         UUID,                     -- supabase auth.users, nullable for anonymous
    purpose         TEXT NOT NULL,
    budget          INT NOT NULL,
    resolution      TEXT,
    variant         TEXT CHECK (variant IN ('value','balanced','upgrade','custom')),
    total_price     INT,
    perf_score      REAL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE build_items (
    build_id        UUID NOT NULL REFERENCES builds(id) ON DELETE CASCADE,
    product_id      INT NOT NULL REFERENCES products(id),
    qty             SMALLINT NOT NULL DEFAULT 1,
    price_at_build  INT NOT NULL,
    PRIMARY KEY (build_id, product_id)
);

CREATE TABLE price_alerts (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id         UUID,
    email           TEXT,
    product_id      INT REFERENCES products(id),
    build_id        UUID REFERENCES builds(id),
    target_price    INT NOT NULL,
    deadline        DATE NOT NULL,
    wait_cost_per_day INT,
    status          TEXT NOT NULL DEFAULT 'active'
                    CHECK (status IN ('active','hit','expired','cancelled')),
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    resolved_at     TIMESTAMPTZ,
    resolved_price  INT,
    CHECK (product_id IS NOT NULL OR build_id IS NOT NULL)
);
CREATE INDEX ON price_alerts (status, deadline);
