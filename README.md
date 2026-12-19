# Rohlik 生鲜电商需求预测与补货决策

## 七仓销量预测 · Power BI 报表

对比六种预测方案，覆盖 7 个仓库、5,432 个仓商品组合。三轮历史测试中，直接与递归分步长加权方案的 **WAPE 为 19.430%**，比直接加权方案低 0.354 个百分点，七个仓库均有改善。

[预测代码与复现步骤](Hybrid30/) · [六组测试结果](Hybrid30/RESULTS.md) · [Power BI 源项目](Hybrid30/PowerBI/) · [演示手册](Hybrid30/PowerBI/演示手册.md)

以下三页从 Power BI Desktop 导出，点击图片可查看大图。如需切换仓库或筛选商品，请按复现步骤在 Power BI Desktop 中打开项目并刷新数据。

### 01　预测表现

![实际销量与预测销量、六组方案 WAPE、七仓及三轮测试误差](Hybrid30/previews/page-1.png)

### 02　融合权重

递归路径的权重从第 1 天的 50% 降至第 14 天的 15%。第 8 至 14 天，分步长加权比固定等权的 WAPE 低约 0.76 个百分点。

![直接和递归预测权重、逐日误差及需求类型对比](Hybrid30/previews/page-2.png)

### 03　七仓销量计划

未来 14 天共有 76,048 条预测。其中 47,021 条有官方经营输入，另外 29,027 条使用历史估计。公开预览已遮盖商品明细，仅展示汇总。预测销量不等于采购量。

![七仓预计销量、每日走势和预测覆盖范围，商品明细已遮盖](Hybrid30/previews/page-3.png)

---

## 单仓补货模拟 · Budapest_1

以下为独立的单仓研究，包含库存成本和数量满足率模拟。两项研究的样本及测试条件不同，误差不宜直接比较。

**Demand forecasting & replenishment for online grocery retail**  
`Python 3.12`　`pandas`　`SQLite`　`LightGBM`　`Power BI`

**预测误差更小，补货效果就一定更好吗？** 在 Budapest_1 仓的实验中，完整 LightGBM 降低了重点商品的预测误差。考虑交期、缺货和过期损耗后，8 周同星期法在基准模拟中以更低成本达到了 95% 的数量满足率目标。

[三页研究报告](docs/report.pdf) · [实验设计与结果](docs/report.md) · [数据准备](data/README.md) · [Power BI 重建指南](dashboard/README.md)

![运营总览，522 种计划商品，全仓历史测试 WAPE 25.29%，模拟满足率 95.41%](docs/page-1.png)

> 五页预览均依据 Power BI 对应的汇总结果重绘。图中不含逐商品明细。模拟成本采用虚拟单位，未执行真实采购。

<details>
<summary>02　商品结构分析</summary>

![商品结构分析](docs/page-2.png)

</details>

<details>
<summary>03　需求预测与模型表现</summary>

![需求预测与模型表现](docs/page-3.png)

</details>

<details>
<summary>04　库存与补货决策</summary>

![库存与补货决策](docs/page-4.png)

</details>

<details>
<summary>05　全仓需求计划与异常预警</summary>

![全仓需求计划与异常预警](docs/page-5.png)

</details>

## 从销量记录到补货建议

```mermaid
flowchart TD
    A[仓库日销量 · 商品属性 · 日历] --> B[核对关联键、缺行与零销量]
    B --> C[ABC-XYZ 分类 · 271 种可分类商品]
    C --> D[重点商品 113 种 · 13 种预测方法]
    D --> E[库存模拟 · 满足率、库存与成本]
    B --> F[全仓历史分层 · 26 轮滚动验证]
    F --> G[历史测试 · 529 种有记录商品]
    F --> H[下一期计划 · 522 种指定商品]
    H --> I[161 种商品需人工复核]
    E --> J[Power BI 决策看板]
    G --> J
    I --> J
```

**如何读这些数字**　重点商品在首次回测前固定。全仓历史测试统计 2024 年 5 月 20 日至 6 月 2 日有记录的商品。下一期计划按 6 月 3 日至 16 日的指定清单生成，三个范围不能直接相加。

## 三个决定

- **预测**　按 26 轮验证锁定完整 LightGBM。重点商品测试 WAPE 从 8 周基线的 21.19% 降至 19.78%，但 AY 组误差有所上升。
- **补货**　113 种商品的基准模拟中，8 周同星期法达到 95.41% 数量满足率，较固定规则平均库存下降 12.53%，模拟成本下降 21.04%。在记录较完整的子集上，策略排名发生变化。
- **复核**　下一期 Budapest_1 官方目标清单共 522 种商品。161 种需复核，其中 11 种长期缺行。先确认在售和供货状态，再判断是否下单。

本项目为个人历史研究。未使用比赛解答或获奖代码，不主张官方排名。

## 从代码复现

使用 Python 3.12，在仓库根目录执行以下 PowerShell 命令。先按[数据说明](data/README.md)准备五个文件。运行会重建两个 results 目录内的同名结果，手工调整应单独保存。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -B run.py
```

已有外部数据时，在运行前设置 `$env:ROHLIK_ROOT = 'D:\your-project'`，其下应有 data/raw/rohlik。不要使用 Python 的 -O 参数，核验依赖断言。

|阅读顺序|文件|关键产物|
|---|---|---|
|01 商品筛选|[SQLite 分类](Rohlik_Study/classify.sql) 与 [数据和预测](Rohlik_Study/forecast.py)|classification、products、validation|
|02 回测与库存|[结果汇总](Rohlik_Study/run.py)、[库存模拟](Rohlik_Study/inventory.py)、[核验](Rohlik_Study/check.py)|holdout、scenarios、next_plan|
|03 全仓扩展|[分层预测](Rohlik_Study/WholeWarehouse/warehouse.py)、[核验](Rohlik_Study/WholeWarehouse/audit.py)|warehouse_scores、planning_list、calendar_forecast|

检查 Rohlik_Study/results 与 Rohlik_Study/WholeWarehouse/results 的 checks.json，两个 status 都应为 PASS。断言适用于本研究的固定比赛快照。报告为静态总结，变更假设后应更新。仓库不附原始数据、逐商品明细、二进制模型或 PBIX。

安装依赖后可先运行 `python -B -m unittest test_metrics`，用合成数据检查误差口径，无需竞赛文件。
