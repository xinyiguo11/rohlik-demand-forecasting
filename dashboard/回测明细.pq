let
csv=(file as text) => Table.PromoteHeaders(Csv.Document(File.Contents(StudyPath & file & ".csv"),[Delimiter=",",Encoding=65001,QuoteStyle=QuoteStyle.Csv]),[PromoteAllScalars=true]),
wh=(file as text)=>csv("WholeWarehouse\results\" & file),
s=wh("observed_backtest"),
r=Table.RenameColumns(s,{{"date","日期"},{"phase","阶段"},{"fold","轮次"}}),
t=Table.TransformColumnTypes(r,{{"actual",type number},{"forecast",type number},{"W8",type number},{"轮次",Int64.Type}},"en-US")
in Table.AddColumn(t,"需求分层",each Record.Field([cold="无历史",inactive="长期缺行",short="短历史",partial="部分覆盖",stable="稳定",variable="高波动",intermittent="间歇"],[tier]),type text)
