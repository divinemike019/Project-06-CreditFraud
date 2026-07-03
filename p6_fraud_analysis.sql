-- ============================================================
--  PROJECT 6 — CREDIT CARD FRAUD INVESTIGATION
--  Dataset  : ULB Credit Card Fraud Detection (Kaggle)
--  Tool     : MySQL Workbench
--  Author   : Charlie | TheBuild Data Analysis Programme
--  Date     : June 2026
-- ============================================================

CREATE DATABASE IF NOT EXISTS credit_fraud;
USE credit_fraud;

CREATE TABLE IF NOT EXISTS credit_transactions (
    id                  BIGINT AUTO_INCREMENT PRIMARY KEY,
    transaction_time    DECIMAL(12,4)  NOT NULL COMMENT 'Seconds elapsed from first transaction',
    v1  DECIMAL(12,6), v2  DECIMAL(12,6), v3  DECIMAL(12,6), v4  DECIMAL(12,6),
    v5  DECIMAL(12,6), v6  DECIMAL(12,6), v7  DECIMAL(12,6), v8  DECIMAL(12,6),
    v9  DECIMAL(12,6), v10 DECIMAL(12,6), v11 DECIMAL(12,6), v12 DECIMAL(12,6),
    v13 DECIMAL(12,6), v14 DECIMAL(12,6), v15 DECIMAL(12,6), v16 DECIMAL(12,6),
    v17 DECIMAL(12,6), v18 DECIMAL(12,6), v19 DECIMAL(12,6), v20 DECIMAL(12,6),
    v21 DECIMAL(12,6), v22 DECIMAL(12,6), v23 DECIMAL(12,6), v24 DECIMAL(12,6),
    v25 DECIMAL(12,6), v26 DECIMAL(12,6), v27 DECIMAL(12,6), v28 DECIMAL(12,6),
    amount              DECIMAL(12,2)  NOT NULL,
    is_fraud            TINYINT(1)     NOT NULL DEFAULT 0,
    INDEX idx_fraud  (is_fraud),
    INDEX idx_time   (transaction_time),
    INDEX idx_amount (amount)
);

-- ── ANALYSIS QUERIES ──────────────────────────────────────────────────────────

-- Q1: Class overview — fraud vs legitimate
SELECT
    is_fraud,
    COUNT(*)                                                        AS transaction_count,
    ROUND(AVG(amount), 2)                                           AS avg_amount_USD,
    ROUND(MIN(amount), 2)                                           AS min_amount_USD,
    ROUND(MAX(amount), 2)                                           AS max_amount_USD,
    ROUND(STDDEV(amount), 2)                                        AS stddev_amount,
    ROUND(COUNT(*) * 100.0 / (SELECT COUNT(*) FROM credit_transactions), 4) AS pct_of_total
FROM credit_transactions
GROUP BY is_fraud;

-- Q2: Hourly fraud rate (time converted to 24-h clock)
SELECT
    FLOOR((transaction_time MOD 86400) / 3600)         AS hour_of_day,
    COUNT(*)                                            AS total_transactions,
    SUM(is_fraud)                                       AS fraud_count,
    ROUND(SUM(is_fraud) * 100.0 / COUNT(*), 4)         AS fraud_rate_pct
FROM credit_transactions
GROUP BY hour_of_day
ORDER BY fraud_rate_pct DESC;

-- Q3: Fraud rate by transaction amount bucket
SELECT
    CASE
        WHEN amount < 10    THEN 'A. Micro    (< $10)'
        WHEN amount < 50    THEN 'B. Small    ($10–$49)'
        WHEN amount < 200   THEN 'C. Medium   ($50–$199)'
        WHEN amount < 1000  THEN 'D. Large    ($200–$999)'
        ELSE                     'E. X-Large  ($1,000+)'
    END                                                 AS amount_bucket,
    COUNT(*)                                            AS total,
    SUM(is_fraud)                                       AS fraud_count,
    ROUND(SUM(is_fraud) * 100.0 / COUNT(*), 4)         AS fraud_rate_pct,
    ROUND(AVG(amount), 2)                               AS avg_amount
FROM credit_transactions
GROUP BY amount_bucket
ORDER BY amount_bucket;

-- Q4: Top hours with highest absolute fraud count
SELECT
    FLOOR((transaction_time MOD 86400) / 3600)         AS hour_of_day,
    SUM(is_fraud)                                       AS fraud_count,
    COUNT(*)                                            AS total_tx,
    ROUND(SUM(is_fraud) * 100.0 / COUNT(*), 4)         AS fraud_rate_pct
FROM credit_transactions
GROUP BY hour_of_day
ORDER BY fraud_count DESC
LIMIT 10;

-- Q5: Distribution of fraud across PCA component ranges (V14 — top predictor)
SELECT
    CASE
        WHEN v14 < -10 THEN 'Very Negative (< -10)'
        WHEN v14 < -5  THEN 'Negative      (-10 to -5)'
        WHEN v14 < 0   THEN 'Slightly Neg  (-5 to 0)'
        WHEN v14 < 5   THEN 'Slightly Pos  (0 to 5)'
        ELSE                'Positive      (> 5)'
    END                                                 AS v14_range,
    COUNT(*)                                            AS total,
    SUM(is_fraud)                                       AS fraud_count,
    ROUND(SUM(is_fraud) * 100.0 / COUNT(*), 4)         AS fraud_rate_pct
FROM credit_transactions
GROUP BY v14_range
ORDER BY fraud_rate_pct DESC;

-- Q6: Fraud detection window — consecutive fraud attempts
SELECT
    a.id                                                AS tx_id,
    a.transaction_time,
    a.amount,
    ROUND(a.transaction_time - b.transaction_time, 2)  AS secs_since_prev_fraud
FROM credit_transactions a
JOIN credit_transactions b ON b.id = a.id - 1
WHERE a.is_fraud = 1
  AND b.is_fraud = 1
ORDER BY a.transaction_time
LIMIT 20;
