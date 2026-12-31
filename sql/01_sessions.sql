-- Number the exchange's trading days, so weekends and holidays are never counted.
CREATE OR REPLACE TABLE sessions AS
SELECT
    trade_date,
    ROW_NUMBER() OVER (ORDER BY trade_date) AS session_no
FROM (SELECT DISTINCT trade_date FROM raw_prices)
ORDER BY trade_date;
