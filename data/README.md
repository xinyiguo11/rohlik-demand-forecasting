# 数据准备

从 [Rohlik Sales Forecasting Challenge v2 数据页](https://www.kaggle.com/competitions/rohlik-sales-forecasting-challenge-v2/data) 获取比赛包。登录 Kaggle，阅读并遵守[比赛规则](https://www.kaggle.com/competitions/rohlik-sales-forecasting-challenge-v2/rules)。如需接受条款，请本人确认。仓库不分发数据。

将以下五个文件放入仓库的 `data/raw/rohlik/`。已有数据时设置环境变量 ROHLIK_ROOT，指向**包含 data 的上一级目录**。结果仍写入当前代码目录。

|文件|粒度与关键字段|用途|
|---|---|---|
|sales_train.csv|unique_id × date，warehouse、sales、availability、sell_price_main、type_0_discount 至 type_6_discount|日销量为目标。历史价格、折扣和可售程度用于特征。total_orders 为仓日数据，跨商品不可相加|
|inventory.csv|unique_id 对应商品与仓库组合，含商品名及品类|商品属性和分组，不能据此还原每日库存|
|calendar.csv|warehouse × date|关联日历，使用假定预测时已知的节假日信息|
|test_weights.csv|商品权重|重点商品的历史 WMAE 辅助评价，不用于训练|
|sales_test.csv|目标商品与日期|限定下一期官方请求行，不能作为已有真实销量|

无需 solution.csv。数据缺行与记录为零分开处理。商品种数均按单仓 unique_id 去重。所有数值沿用比赛单位，估算销售价值为每日销量乘售价后求和。不要向仓库提交下载凭证、逐行结果或含数据的工作簿。
