-- Give each share one row for every trading day between its first and last.
-- A share can have no row on a day: Mumias Sugar (MSC) lacks 552 of 2,941. Without this, "the last 20 rows"
-- could reach back months. The grid stops at the last date, so a delisted share is not counted as quiet.
CREATE OR REPLACE TABLE stock_bounds AS
SELECT stock_code, MIN(trade_date) AS first_date, MAX(trade_date) AS last_date
FROM raw_prices
GROUP BY stock_code;

CREATE OR REPLACE TABLE session_grid AS
SELECT
    b.stock_code,
    s.trade_date,
    s.session_no,
    p.close_price,
    p.day_low,
    p.day_high,
    p.volume
FROM stock_bounds AS b
JOIN sessions AS s
    ON s.trade_date BETWEEN b.first_date AND b.last_date
LEFT JOIN raw_prices AS p
    ON p.stock_code = b.stock_code AND p.trade_date = s.trade_date
ORDER BY b.stock_code, s.session_no;
