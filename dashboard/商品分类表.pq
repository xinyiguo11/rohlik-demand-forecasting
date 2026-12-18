let
    source = Table.PromoteHeaders(Csv.Document(File.Contents(StudyPath & "results\classification.csv"),[Delimiter=",", Encoding=65001])),
    typed = Table.TransformColumnTypes(source,{{"unique_id",Int64.Type},{"value_proxy",type number},{"cv",type number},{"zero_pct",type number},{"cumulative_pct",type number},{"observed_days",Int64.Type},{"missing_days",Int64.Type},{"zero_days",Int64.Type},{"avg_sales",type number}},"en-US"),
    scaled = Table.TransformColumns(typed,{{"zero_pct",each _ / 100,Percentage.Type},{"cumulative_pct",each _ / 100,Percentage.Type}})
in Table.RenameColumns(scaled,{{"unique_id","商品仓库组合编号"},{"value_proxy","估算销售价值"},{"abc","ABC分类"},{"xyz","XYZ分类"},{"segment","ABC-XYZ分类"},{"name","商品名称"},{"category","商品类别"},{"cv","需求变异系数"}})
