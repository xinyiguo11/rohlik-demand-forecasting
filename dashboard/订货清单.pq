let
csv=(file as text) => Table.PromoteHeaders(Csv.Document(File.Contents(StudyPath & file & ".csv"),[Delimiter=",",Encoding=65001,QuoteStyle=QuoteStyle.Csv]),[PromoteAllScalars=true]),
wh=(file as text)=>csv("WholeWarehouse\results\" & file),
s=csv("results\next_plan"),t=Table.RenameColumns(s,{{"name","名称"},{"review","状态"}})
in Table.TransformColumnTypes(t,{{"proposed",type number},{"W8_14d",type number}},"en-US")
