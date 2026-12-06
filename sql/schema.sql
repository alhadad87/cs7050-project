DROP SCHEMA IF EXISTS dw CASCADE;
CREATE SCHEMA dw;

CREATE TABLE dw.dim_driver (
  driver_key     SERIAL PRIMARY KEY,
  driver_id      VARCHAR(10) UNIQUE NOT NULL,
  driver_name    VARCHAR(100),
  home_plant_id  VARCHAR(10)
);

CREATE TABLE dw.dim_facility (
  facility_key   SERIAL PRIMARY KEY,
  facility_id    VARCHAR(10) UNIQUE NOT NULL,
  facility_name  VARCHAR(120),
  state          CHAR(2),
  facility_type  VARCHAR(10)
);

CREATE TABLE dw.dim_date (
  date_key       INT PRIMARY KEY,
  full_date      DATE NOT NULL,
  day_name       VARCHAR(10),
  iso_week       SMALLINT,
  month          SMALLINT,
  month_name     VARCHAR(10),
  quarter        SMALLINT,
  year           SMALLINT
);

CREATE TABLE dw.dim_checkpoint (
  checkpoint_key SMALLINT PRIMARY KEY,
  stage_name     VARCHAR(30) UNIQUE NOT NULL,
  stage_order    SMALLINT,
  location_type  VARCHAR(10)
);

CREATE TABLE dw.dim_route_leg (
  route_leg_key  SERIAL PRIMARY KEY,
  trip_id        VARCHAR(20) NOT NULL,
  leg_number     SMALLINT NOT NULL,
  total_legs     SMALLINT,
  is_plant_leg   BOOLEAN,
  UNIQUE (trip_id, leg_number)
);

CREATE TABLE dw.fact_postal_transit_lifecycle (
  scan_key       BIGSERIAL PRIMARY KEY,
  scan_id        VARCHAR(12) UNIQUE NOT NULL,
  driver_key     INT      REFERENCES dw.dim_driver,
  facility_key   INT      REFERENCES dw.dim_facility,
  date_key       INT      REFERENCES dw.dim_date,
  checkpoint_key SMALLINT REFERENCES dw.dim_checkpoint,
  route_leg_key  INT      REFERENCES dw.dim_route_leg,
  scan_ts        TIMESTAMP NOT NULL,
  is_physical    SMALLINT NOT NULL CHECK (is_physical IN (0,1)),
  pallet_count   SMALLINT CHECK (pallet_count >= 0),
  driver_note    TEXT
);

CREATE INDEX ON dw.fact_postal_transit_lifecycle (driver_key);
CREATE INDEX ON dw.fact_postal_transit_lifecycle (facility_key);
CREATE INDEX ON dw.fact_postal_transit_lifecycle (date_key);

INSERT INTO dw.dim_checkpoint VALUES
 (1,'Pallet Load',1,'Stop'), (2,'Origin Departure',2,'Stop'),
 (3,'Plant Arrival',3,'Plant'), (4,'Offload',4,'Plant'), (5,'Plant Departure',5,'Plant');

INSERT INTO dw.dim_date
SELECT to_char(d,'YYYYMMDD')::int, d, trim(to_char(d,'Day')),
       extract(week from d), extract(month from d), trim(to_char(d,'Month')),
       extract(quarter from d), extract(year from d)
FROM generate_series('2026-01-01'::date, '2026-12-31'::date, '1 day') AS d;
