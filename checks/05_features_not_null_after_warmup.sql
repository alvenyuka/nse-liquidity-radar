-- After 20 days of history, average volume and days missed must not be empty.
-- volume_zscore_60d can be, when volume did not change for 60 days.
SELECT stock_code, session_no, trailing_count_20d
FROM features_final
WHERE trailing_count_20d >= 20 AND (avg_volume_20d IS NULL OR zeros_share_20d IS NULL);
