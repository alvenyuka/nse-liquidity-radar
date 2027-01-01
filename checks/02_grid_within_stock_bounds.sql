-- No rows before a share's first date or after its last.
SELECT g.stock_code, g.trade_date
FROM session_grid AS g
JOIN stock_bounds AS b ON b.stock_code = g.stock_code
WHERE g.trade_date < b.first_date OR g.trade_date > b.last_date;
