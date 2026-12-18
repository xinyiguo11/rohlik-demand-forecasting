let
csv=(file as text) => Table.PromoteHeaders(Csv.Document(File.Contents(StudyPath & file & ".csv"),[Delimiter=",",Encoding=65001,QuoteStyle=QuoteStyle.Csv]),[PromoteAllScalars=true]),
wh=(file as text)=>csv("WholeWarehouse\results\" & file),
s=Table.Combine(List.Transform({"W8","Fixed","Selected"},each csv("results\inventory_" & _))),
r=Table.AddColumn(s,"策略",each Record.Field([Fixed="固定目标",W8="8周同星期",Selected="LightGBM"],[policy]),type text),
t=Table.AddColumn(r,"月份",each Text.Start([date],7),type text)
in Table.TransformColumnTypes(t,List.Transform({"demand","served","lost","closing","cost","expired","order_qty"},each {_,type number}),"en-US")
