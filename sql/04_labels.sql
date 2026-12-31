-- The answer: did the share miss at least one of the next 5 days (today left out)? Then the same for the last 5 days.
-- The answer is empty on a share's last 5 days, because the future is not known.
CREATE OR REPLACE TABLE labels AS
WITH base AS (
    SELECT
        stock_code,
        session_no,
        is_untraded,
        MAX(is_untraded) OVER trailing5 AS trailing_illiquid_5_raw,
        COUNT(*) OVER trailing5 AS trailing_count_5,
        MAX(is_untraded) OVER forward5 AS forward_illiquid_5_raw,
        COUNT(*) OVER forward5 AS forward_count_5
    FROM features_final
    WINDOW
        trailing5 AS (PARTITION BY stock_code ORDER BY session_no ROWS BETWEEN {{TRAILING_WINDOW_MINUS_1}} PRECEDING AND CURRENT ROW),
        forward5 AS (PARTITION BY stock_code ORDER BY session_no ROWS BETWEEN 1 FOLLOWING AND {{FORWARD_WINDOW_DAYS}} FOLLOWING)
)
SELECT
    stock_code,
    session_no,
    CASE WHEN trailing_count_5 >= {{FORWARD_WINDOW_DAYS}} THEN trailing_illiquid_5_raw END AS trailing_illiquid_5,
    CASE WHEN trailing_count_5 >= {{FORWARD_WINDOW_DAYS}} THEN 1 - trailing_illiquid_5_raw END AS currently_liquid,
    CASE WHEN forward_count_5 >= {{FORWARD_WINDOW_DAYS}} THEN forward_illiquid_5_raw END AS is_illiquid_next_5d
FROM base;
