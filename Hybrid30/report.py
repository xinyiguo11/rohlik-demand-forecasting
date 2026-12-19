from direct import P,pd
get=lambda k:pd.read_csv(P/(k+'.csv'))
s=get('scores')
w=get('weights')
z=s.iloc[1]
def table(df):
    columns=['scope','rows',*'ABCDEF','F_minus_B','F_minus_E']
    lines=['|范围|行数|A|B|C|D|E|F|F−B|F−E|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for row in df[columns].itertuples(index=False,name=None):
        lines.append('|'+str(row[0])+'|'+str(row[1])+'|'+'|'.join(f'{x:.4f}' for x in row[2:])+'|')
    return '\n'.join(lines)
def diff(v):return ('下降' if v<0 else '上升')+f'{abs(v):.4f} 个百分点'
summary=f"""# 七仓六组预测实验结果

测试期共 {z.rows:,} 行。总体 WAPE 最低的是 {z[list('ABCDEF')].astype(float).idxmin()} 组。F 相对上一轮方法 B {diff(z.F-z.B)}，相对等权混合 E {diff(z.F-z.E)}。等权混合 E 相对直接等权 A {diff(z.E-z.A)}。F 在 3 轮中有 {(s.iloc[2:].F_minus_B<0).sum()} 轮优于 B，在 7 仓中有 {(get('by_warehouse').F_minus_B<0).sum()} 仓优于 B。

A 为直接等权，B 为直接分步长加权，C、D 分别为递归 LightGBM 和递归 XGBoost，E 为两条路径等权，F 为两条路径按步长加权。WAPE 越小越好，单位为 %，差值单位为百分点。六轮校准用于拟合权重，结论以 test 三轮合并为准。日期为每轮起点。

{table(s)}

## 分仓

{table(get('by_warehouse'))}

## 预测远近

{table(get('by_period'))}

## 需求类型

{table(get('by_segment'))}

## 递归路径的实际权重

14 天依次为 {'、'.join(f'{x:.0%}' for x in w.F_recursive)}。权重在测试前锁定。F 的总体偏差为 {z.bias_F:+.3f}%，B 为 {z.bias_B:+.3f}%，正值表示高估。

只有三个测试窗口，且历史回测假定目标日经营输入已知。详见[实验设计、原作来源和局限](README.md)。
"""
(P/'RESULTS.md').write_text(summary,encoding='utf-8')
