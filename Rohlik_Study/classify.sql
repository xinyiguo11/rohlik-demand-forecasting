-- 第 8 个练习：Budapest_1，使用第一次回测截止日及以前的 52 周
-- 输入表 sales_train 和 inventory。可在 MySQL 8 中使用，教学脚本也支持 SQLite。
-- 第一步：每个商品仓库组合汇总成一行。缺行不算零销量。
WITH metrics AS (
    SELECT unique_id, warehouse,
           COUNT(*) AS observed_days,
           SUM(CASE WHEN sales = 0 THEN 1 ELSE 0 END) AS zero_days,
           AVG(sales) AS avg_sales,
           STDDEV_POP(sales) / NULLIF(AVG(sales), 0) AS cv,
           SUM(sales * sell_price_main) AS value_proxy
    FROM sales_train
    WHERE warehouse = 'Budapest_1'
      AND date BETWEEN '2022-05-23' AND '2023-05-21'
    GROUP BY unique_id, warehouse
),
-- 第二步：只对覆盖至少 90% 且有销量的商品排名，避免短历史商品直接落入 C 类。
ranked AS (
    SELECT unique_id,
           SUM(value_proxy) OVER (
               ORDER BY value_proxy DESC, unique_id
               ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
           ) AS running_value,
           SUM(value_proxy) OVER () AS total_value
    FROM metrics
    WHERE observed_days >= 328 AND avg_sales > 0
),
-- 第三步：按加入当前商品之前的累计占比分 ABC，跨过阈值的商品归前一档。
classified AS (
    SELECT m.*, r.running_value / NULLIF(r.total_value, 0) AS cumulative_share,
           CASE
               WHEN r.unique_id IS NULL THEN NULL
               WHEN r.running_value - m.value_proxy < 0.80 * r.total_value THEN 'A'
               WHEN r.running_value - m.value_proxy < 0.95 * r.total_value THEN 'B'
               ELSE 'C'
           END AS abc,
           CASE
               WHEN r.unique_id IS NULL THEN NULL
               WHEN m.cv <= 0.5 THEN 'X'
               WHEN m.cv <= 1.0 THEN 'Y'
               ELSE 'Z'
           END AS xyz
    FROM metrics m
    LEFT JOIN ranked r ON m.unique_id = r.unique_id
)
-- 第四步：关联商品名称，保留未分组商品并说明原因。
SELECT c.unique_id, c.warehouse, p.name, p.L1_category_name_en AS category,
       c.observed_days, 364 - c.observed_days AS missing_days, c.zero_days,
       ROUND(100.0 * c.zero_days / c.observed_days, 2) AS zero_pct,
       ROUND(c.avg_sales, 4) AS avg_sales, ROUND(c.cv, 4) AS cv,
       ROUND(c.value_proxy, 2) AS value_proxy,
       ROUND(100 * c.cumulative_share, 3) AS cumulative_pct, c.abc, c.xyz,
       CASE WHEN c.observed_days < 328 THEN '记录不足'
            WHEN c.avg_sales = 0 THEN '全零'
            ELSE CONCAT(c.abc, c.xyz) END AS segment
FROM classified c
LEFT JOIN inventory p ON c.unique_id = p.unique_id AND c.warehouse = p.warehouse
ORDER BY c.abc IS NULL, c.value_proxy DESC, c.unique_id;
