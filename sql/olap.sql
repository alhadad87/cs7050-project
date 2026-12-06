-- OLAP report suite. Each query starts with "-- name:" so olap_reports.py can run it.

-- name: rollup_quarter_month
-- ROLL-UP: driver compliance by year > quarter > month (drivers under 100% only)
SELECT d.driver_id, dt.year, dt.quarter, dt.month,
       COUNT(*)                           AS scans,
       SUM(1 - f.is_physical)             AS no_msp_count,
       ROUND(AVG(f.is_physical) * 100, 2) AS compliance_pct
FROM dw.fact_postal_transit_lifecycle f
JOIN dw.dim_driver d USING (driver_key)
JOIN dw.dim_date  dt USING (date_key)
GROUP BY d.driver_id, ROLLUP (dt.year, dt.quarter, dt.month)
HAVING AVG(f.is_physical) < 1
ORDER BY d.driver_id, dt.year NULLS LAST, dt.quarter NULLS LAST, dt.month NULLS LAST;

-- name: weekly_grouping_sets
-- GROUPING SETS: weeks do not nest inside months, so week cannot share a ROLLUP hierarchy
SELECT d.driver_id, dt.year, dt.quarter, dt.month, dt.iso_week,
       CASE WHEN GROUPING(dt.iso_week) = 0 THEN 'week'
            WHEN GROUPING(dt.month)    = 0 THEN 'month'
            WHEN GROUPING(dt.quarter)  = 0 THEN 'quarter'
            ELSE 'all' END                AS period_level,
       COUNT(*)                           AS scans,
       SUM(1 - f.is_physical)             AS no_msp_count,
       ROUND(AVG(f.is_physical) * 100, 2) AS compliance_pct
FROM dw.fact_postal_transit_lifecycle f
JOIN dw.dim_driver d USING (driver_key)
JOIN dw.dim_date  dt USING (date_key)
GROUP BY GROUPING SETS ((d.driver_id, dt.year, dt.iso_week),
                        (d.driver_id, dt.year, dt.month),
                        (d.driver_id, dt.year, dt.quarter),
                        (d.driver_id))
HAVING AVG(f.is_physical) < 1
ORDER BY d.driver_id, period_level, dt.year, dt.quarter, dt.month, dt.iso_week;

-- name: pivot_by_stage
-- PIVOT: one column per checkpoint stage
SELECT d.driver_id,
  ROUND(100 * AVG(f.is_physical) FILTER (WHERE c.stage_name = 'Pallet Load'), 1)      AS pallet_load,
  ROUND(100 * AVG(f.is_physical) FILTER (WHERE c.stage_name = 'Origin Departure'), 1) AS origin_departure,
  ROUND(100 * AVG(f.is_physical) FILTER (WHERE c.stage_name = 'Plant Arrival'), 1)    AS plant_arrival,
  ROUND(100 * AVG(f.is_physical) FILTER (WHERE c.stage_name = 'Offload'), 1)          AS offload,
  ROUND(100 * AVG(f.is_physical) FILTER (WHERE c.stage_name = 'Plant Departure'), 1)  AS plant_departure
FROM dw.fact_postal_transit_lifecycle f
JOIN dw.dim_driver d USING (driver_key)
JOIN dw.dim_checkpoint c USING (checkpoint_key)
GROUP BY d.driver_id
ORDER BY pallet_load;

-- name: slice_pallet_load
-- SLICE: fix one dimension (checkpoint = Pallet Load)
SELECT d.driver_id, COUNT(*) AS scans,
       ROUND(AVG(f.is_physical) * 100, 2) AS compliance_pct
FROM dw.fact_postal_transit_lifecycle f
JOIN dw.dim_driver d USING (driver_key)
JOIN dw.dim_checkpoint c USING (checkpoint_key)
WHERE c.stage_name = 'Pallet Load'
GROUP BY d.driver_id
ORDER BY compliance_pct;

-- name: dice_q3_stops
-- DICE: fix several dimensions (Q3 x July-August x Stop facilities)
SELECT fa.facility_id, fa.facility_name, dt.month_name,
       COUNT(*) AS scans, ROUND(AVG(f.is_physical) * 100, 2) AS compliance_pct
FROM dw.fact_postal_transit_lifecycle f
JOIN dw.dim_facility fa USING (facility_key)
JOIN dw.dim_date dt USING (date_key)
WHERE dt.quarter = 3 AND dt.month IN (7, 8) AND fa.facility_type = 'Stop'
GROUP BY fa.facility_id, fa.facility_name, dt.month, dt.month_name
ORDER BY compliance_pct, fa.facility_id, dt.month;

-- name: drilldown_worst_driver
-- DRILL-DOWN: from the least compliant driver to every No MSP event (day x facility x stage)
WITH worst AS (
  SELECT driver_key FROM dw.fact_postal_transit_lifecycle
  GROUP BY driver_key ORDER BY AVG(is_physical) LIMIT 1)
SELECT d.driver_id, dt.full_date, fa.facility_id, c.stage_name, f.driver_note
FROM dw.fact_postal_transit_lifecycle f
JOIN worst USING (driver_key)
JOIN dw.dim_driver d USING (driver_key)
JOIN dw.dim_date dt USING (date_key)
JOIN dw.dim_facility fa USING (facility_key)
JOIN dw.dim_checkpoint c USING (checkpoint_key)
WHERE f.is_physical = 0
ORDER BY dt.full_date, fa.facility_id, c.stage_order;
