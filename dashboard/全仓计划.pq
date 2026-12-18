let
csv=(file as text) => Table.PromoteHeaders(Csv.Document(File.Contents(StudyPath & file & ".csv"),[Delimiter=",",Encoding=65001,QuoteStyle=QuoteStyle.Csv]),[PromoteAllScalars=true]),
wh=(file as text)=>csv("WholeWarehouse\results\" & file),
s=Table.SelectRows(wh("calendar_forecast"),each [requested]="1"),
p=wh("planning_list"),
j=Table.NestedJoin(s,{"unique_id"},p,{"unique_id"},"plan",JoinKind.LeftOuter),
k=Table.ExpandTableColumn(j,"plan",{"name","L1_category_name_en","review","gap_days","tier"},{"商品","品类","复核","gap_days","tier"}),
r=Table.AddColumn(k,"分层",each Record.Field([cold="无历史",inactive="长期缺行",short="短历史",partial="部分覆盖",stable="稳定",variable="高波动",intermittent="间歇"],[tier]),type text),
v=Table.RenameColumns(r,{{"date","计划日期"},{"unique_id","编号"}})
in Table.TransformColumnTypes(v,{{"forecast",type number},{"gap_days",Int64.Type}},"en-US")
