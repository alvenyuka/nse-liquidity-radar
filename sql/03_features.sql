-- Four clues for each day, using only that day and earlier ones.
-- A day with no volume, or no row in the files, counts as no trade.
CREATE OR REPLACE TABLE features_raw AS
WITH flagged AS (
    SELECT
        *,
        CASE WHEN volume IS NULL OR volume <= 0 THEN 1 ELSE 0 END AS is_untraded,
        COALESCE(volume, 0) AS volume_or_zero,
        close_price / LAG(close_price) OVER (PARTITION BY stock_code ORDER BY session_no) - 1 AS daily_return
    FROM session_grid
)
SELECT
    *,
    AVG(volume_or_zero) OVER w20 AS avg_volume_20d,
    STDDEV_SAMP(daily_return) OVER w20 AS volatility_20d,
    AVG(CAST(is_untraded AS DOUBLE)) OVER w20 AS zeros_share_20d,
    -- When all 60 volumes are equal this divides by zero. NULLIF leaves the clue empty instead of NaN.
    (volume_or_zero - AVG(volume_or_zero) OVER w60) / NULLIF(STDDEV_SAMP(volume_or_zero) OVER w60, 0) AS volume_zscore_60d,
    COUNT(*) OVER w20 AS trailing_count_20d,
    COUNT(*) OVER w60 AS trailing_count_60d
FROM flagged
WINDOW
    w20 AS (PARTITION BY stock_code ORDER BY session_no ROWS BETWEEN {{SHORT_WINDOW_MINUS_1}} PRECEDING AND CURRENT ROW),
    w60 AS (PARTITION BY stock_code ORDER BY session_no ROWS BETWEEN {{LONG_WINDOW_MINUS_1}} PRECEDING AND CURRENT ROW);

-- A clue stays empty until the share has a full 20 (or 60) days of history.
CREATE OR REPLACE TABLE features_final AS
SELECT
    stock_code, trade_date, session_no, close_price, day_low, day_high, volume,
    is_untraded, daily_return,
    CASE WHEN trailing_count_20d >= {{SHORT_WINDOW_DAYS}} THEN avg_volume_20d END AS avg_volume_20d,
    CASE WHEN trailing_count_20d >= {{SHORT_WINDOW_DAYS}} THEN volatility_20d END AS volatility_20d,
    CASE WHEN trailing_count_20d >= {{SHORT_WINDOW_DAYS}} THEN zeros_share_20d END AS zeros_share_20d,
    CASE WHEN trailing_count_60d >= {{LONG_WINDOW_DAYS}} THEN volume_zscore_60d END AS volume_zscore_60d,
    trailing_count_20d,
    trailing_count_60d
FROM features_raw;
