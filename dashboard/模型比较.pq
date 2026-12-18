let
    source = Table.PromoteHeaders(Csv.Document(File.Contents(StudyPath & "WholeWarehouse\results\warehouse_scores.csv"),[Delimiter=",", Encoding=65001])),
    typed = Table.TransformColumnTypes(source,{{"MAE",type number},{"Bias",type number},{"WAPE",type number}},"en-US")
in Table.RenameColumns(typed,{{"phase","阶段"},{"model","方法"}})
