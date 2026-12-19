# 数据准备

从 [Rohlik Sales Forecasting Challenge v2 数据页](https://www.kaggle.com/competitions/rohlik-sales-forecasting-challenge-v2/data) 获取比赛包。登录 Kaggle，阅读并遵守[比赛规则](https://www.kaggle.com/competitions/rohlik-sales-forecasting-challenge-v2/rules)。如需接受条款，请本人确认。仓库不分发数据。

将以下文件放在仓库的 `data/raw/rohlik/` 目录，或将环境变量 `ROHLIK_DATA` 指向直接包含这些 CSV 的文件夹。

| 文件 | 用途 |
|---|---|
| sales_train.csv | 历史销售、价格、订单、促销和可售率 |
| inventory.csv | 仓商品组合、商品名及品类 |
| calendar.csv | 仓库日历、假期和闭店标志 |
| sales_test.csv | 官方预测范围及给定的未来经营信息 |
| solution.csv | 按官方模板校验预测键与输出顺序 |

本项目用总体 WAPE 比较模型，不使用 test_weights.csv。缺失销售记录不视为零销量。订单量不能跨商品直接求和。

[返回预测项目](../Hybrid30/)
