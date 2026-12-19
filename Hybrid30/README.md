# 七仓销量预测与 Power BI 交互报表

![历史测试汇总图](overview.svg)

上图由实验汇总值绘制。[查看完整结果](RESULTS.md) · [Power BI 源项目](PowerBI/) · [演示手册](PowerBI/演示手册.md)

## 本地复现

1. 按[数据准备](../data/README.md)取得官方文件。本扩展还需 solution.csv 用于对齐模板。将文件放入仓库 data/raw/rohlik 或设置 ROHLIK_DATA 指向 CSV 文件夹。
2. 在 Windows 的 Python 3.11 环境中进入 Hybrid30，依次执行以下命令。直接模型复用已有 npz 缓存，换数据或参数时请用全新工作目录。
3. 用 Power BI Desktop 打开 PowerBI/Rohlik.pbip。在「转换数据 → 管理参数」将 ForecastFolder 改为本机 Hybrid30 文件夹的绝对路径（末尾不加反斜杠），应用并刷新。三个输入是 backtest.csv、all_14d.csv、weights.csv。可另存为 PBIX。公开项目不含逐行数据、缓存或账号设置。

```powershell
python -m pip install -r requirements.txt
python direct.py A
python direct.py B
python recursive.py
python segments.py
python evaluate.py
python check.py
python report.py
```


## 来源和改造

- [LGreig，第 1 名](https://www.kaggle.com/competitions/rohlik-sales-forecasting-challenge-v2/writeups/golden-1st-place-solution) 按预测步长分别训练 LightGBM、XGBoost。这里继承 Champion28 的直接模型实现，包括同类商品相对价格、折扣、可售率和订单量条件均值。等权只是本次设定。
- [Farukcan Saglam（greysky），第 2 名](https://www.kaggle.com/competitions/rohlik-sales-forecasting-challenge-v2/discussion/563117) 在 2025-02-16 的获奖说明中介绍了滚动回填、平方根变换、价格与订单量修正、14 天价格基准及残差学习。作者使用 RealMLP、TabM、CatBoost、LightGBM、XGBoost 五种模型，并用最后两周验证。他曾尝试随机遮蔽部分特征，后来停用。
- 本次只使用两种树模型。递归时，先用主价乘以一减最大折扣得到有效价。过去 14 天各日销量乘以当日与目标日有效价之比，再取有效均值，缺失时回退到近期均量或历史尺度。训练标签为实际销量平方根减基准平方根，预测时加回基准的平方根，截断为非负后平方。变换与基准的组合顺序是本项目选择。另按 1 至 7、14、21、28 天构造销量滞后、价格和订单量修正特征。两个递归模型分别回填各自预测值，更新 7 天统计、滞后和价格基准。起点前的长期统计保持固定，树模型原生处理缺失。没有复刻全部特征或神经网络。
- 因递归路径同时加入了残差学习和新特征，A 对 E 衡量整条路径的增量，无法单独识别递归本身的贡献。

## 六组定义

令 L、X 分别为直接 LightGBM 和 XGBoost，R 为两种递归模型的均值。

|组|预测|
|---|---|
|A|直接等权 (L + X) / 2|
|B|直接分步长加权 wL + (1−w)X，沿用上一轮方法并重新校准|
|C|递归 LightGBM|
|D|递归 XGBoost|
|E|两条路径等权 (A + R) / 2|
|F|两条路径分步长加权 vA + (1−v)R|

w 和 v 分开拟合，每个步长独立搜索 0 到 1，步长 0.01，最小化六轮合计绝对误差，并列优先靠近 0.5。只用校准段学习一次并锁定。重点看 F 相对 B 能否改善、F 相对 E 是否值得加权，以及 E 相对 A 能否直接受益于混合。F 允许将递归权重降至零。

## 时间边界

全部日期为 2024 年。1 月 29 日至 4 月 21 日连续六轮校准。测试依次为 4 月 22 日至 5 月 5 日、5 月 6 日至 19 日、5 月 20 日至 6 月 2 日。正式预测 6 月 3 日至 16 日。每轮 14 天。测试窗口彼此无重叠，后轮可使用前轮已经产生的销量重新拟合基础模型。历史日期曾在旧项目中使用，不能视为从未接触过的外部样本。

每轮 28 个直接模型和 2 个递归模型，十轮共 300 次拟合。初始取 32 个起点，间隔 8 天，最后一个起点距首次校准 14 天。每个直接模型学习相应步长的标签，递归模型学习下一天的标签。各轮结束后将该轮起点样本追加到训练集。每次提升 80 轮。为保持可比性未单独调参。

WAPE 和偏差均以实际销量总和为分母，前者分子为绝对误差之和，后者为预测减实际的总和。表内为百分数，差值为百分点。只评估实际销量有记录的行，缺行不补零。按 1–3、4–7、8–14 天分段。按每个起点前 84 天的有效记录数除以正销量日数近似需求间隔，正销量的变异系数平方衡量波动，[分界值参考 1.32 和 0.49](https://www.politesi.polimi.it/retrieve/a81cb05c-f5c3-616b-e053-1605fe0a889a/2018_10_Ratti.pdf#page=76)。少于 42 个观测日标为 limited，其他不足 2 个正销量日标为 rare。分组仅用于诊断。

回测假定目标日订单量、售价和折扣已知，未输入目标日可售率或真实销量。official=1 的未来行有官方逐行经营输入，其余 29,027 行用起点前 12 周同星期订单量、4 周同星期价格和零折扣估算。预测缺行也可能对应停售、未上架或资料不足，gap 表示起点前连续无销售记录天数，−1 为无历史。全量预测不能直接当成采购建议，测试误差不能外推为补齐行精度。
