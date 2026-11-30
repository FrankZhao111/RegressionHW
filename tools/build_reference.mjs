// Authoring source for the editable reference deck. Numeric inputs are saved outputs.
import fs from 'node:fs/promises';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import {Presentation,PresentationFile} from '@oai/artifact-tool';

const repo=path.resolve(process.argv[2] || path.join(import.meta.dirname,'..'));
const work=path.resolve(process.env.REGRESSION_PRESENTATION_WORK || path.join(repo,'..','.regression_presentation_work'));
const rev=process.env.REGRESSION_DECK_REVISION || '1';
const skill=process.env.PRESENTATIONS_SKILL_DIR || '/home/agent/.codex/skills/builtins/presentations';
const {finalizePresentation,applyPresentationChartFont}=await import(pathToFileURL(path.join(skill,'container_tools/artifact_tool_utils.mjs')).href);
const load=async file=>JSON.parse(await fs.readFile(path.join(repo,'outputs',file),'utf8'));
const [model,fit,auction,comparison,example]=await Promise.all(['model.json','test_metrics.json','auction_summary.json','training_model_comparison.json','example_decision.json'].map(load));
const predictions=(await fs.readFile(path.join(repo,'outputs','test_predictions.csv'),'utf8')).trim().split('\n');
const header=predictions.shift().split(',');
const rows=predictions.map(line=>Object.fromEntries(line.split(',').map((value,i)=>[header[i],value])));
const FONT='Liberation Sans',INK='#111827',BLUE='#245A7A',GRAY='#78838F';
const fmt=(x,n=0)=>Number(x).toLocaleString('en-US',{minimumFractionDigits:n,maximumFractionDigits:n});
const money=(x,n=0)=>(x<0?'-$':'$')+fmt(Math.abs(x),n);
const dec=(x,n=3)=>Number(x).toFixed(n);
const deck=Presentation.create({slideSize:{width:1280,height:720}});
function text(slide,name,value,x,y,w,h,pt=18,bold=false,color=INK){
 const s=slide.shapes.add({name,geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{style:'solid',fill:'none',width:0}});
 s.text=value;s.text.style={fontSize:`${pt}pt`,typeface:FONT,bold,color,alignment:'left',verticalAlignment:'top',wrap:'square',autoFit:'none',insets:0};return s;
}
function table(slide,name,values,x,y,widths,heights,pt=17){
 const t=slide.tables.add({name,rows:values.length,columns:values[0].length,left:x,top:y,width:widths.reduce((a,b)=>a+b,0),height:heights.reduce((a,b)=>a+b,0),columnWidths:widths,values});
 t.styleOptions={headerRow:false,bandedRows:false};t.borders.assign({style:'solid',fill:'#CBD2D9',width:.6});
 for(let r=0;r<values.length;r++){t.rows[r].height=heights[r];for(let c=0;c<values[r].length;c++){
  const cell=t.getCell(r,c);cell.fill=r===0?'#EDF1F4':'#FFFFFF';
  cell.text.style={fontSize:`${pt}pt`,typeface:FONT,bold:r===0,color:INK,alignment:c===0?'left':'center',verticalAlignment:'middle',wrap:'square',autoFit:'none',insets:{left:10,right:8,top:4,bottom:4}};
 }}return t;
}
function notes(slide,body,files){slide.speakerNotes.text=body+'\n\nCalculation sources:\n'+files.map(f=>'https://github.com/FrankZhao111/RegressionHW/blob/main/'+f).join('\n');}

const s1=deck.slides.add();s1.background.fill='#FFFFFF';
text(s1,'title','Used-car auction buying',56,85,1168,100,46,true);
text(s1,'subtitle','Linear regression v1',56,204,1168,60,30);
text(s1,'author','Frank Zhao',56,320,1168,40,23);
text(s1,'question','Can retail-price estimates improve which cars the dealer buys?',56,420,1168,80,25);
const repoText=text(s1,'repository','github.com/FrankZhao111/RegressionHW',56,565,1168,40,19,false,BLUE);
repoText.text.get('github.com/FrankZhao111/RegressionHW').link={uri:'https://github.com/FrankZhao111/RegressionHW',isExternal:true};
text(s1,'standalone','Standalone model: run_model.py',56,617,1168,36,19);
notes(s1,'The business question is whether predictions of retail sale prices improve the dealer\'s auction buying. The existing baseline predicts the training mean for every car. The supplied assignment defines the $1,500 preparation cost and provides 240 retail sales and 40 independent auction lots. Original collection/generation details and exact calendar dates are unspecified.', ['docs/assignment.md','README.md','run_model.py']);

const s2=deck.slides.add();s2.background.fill='#FFFFFF';
text(s2,'headline','Retail price estimates on 72 unseen cars',48,30,1184,60,32,true);
text(s2,'data','240 prior-year sales. Random 70/30 split: 168 train, 72 test. Seed 42.',48,110,1184,34,18);
text(s2,'model','OLS predicts sale price from mileage, age, horsepower and accident history.',48,153,1184,34,18);
text(s2,'selection','Dropped owners: p=0.865. Training adjusted R²='+dec(model.training_adjusted_r_squared)+'.',48,196,1184,34,18,false,'#475569');
const actual=rows.map(r=>Number(r.Sale_Price));
const roundCurrency=values=>values.map(v=>Number(Number(v).toFixed(2)));
const chart=s2.charts.add('scatter',{
 position:{left:48,top:252,width:686,height:378},title:'Actual vs predicted retail price',titleTextStyle:{typeface:FONT,fontSize:'20pt',bold:true,color:INK},
 scatterOptions:{style:'lineWithMarkers',varyColors:false},hasLegend:true,legend:{position:'bottom',textStyle:{typeface:FONT,fontSize:'14pt',color:INK}},
 series:[
  {name:'Baseline',xValues:actual,values:roundCurrency(rows.map(r=>r.baseline_prediction)),marker:{symbol:'circle',size:5,fill:GRAY},line:{style:'solid',fill:'none',width:0}},
  {name:'v1',xValues:actual,values:roundCurrency(rows.map(r=>r.v1_prediction)),marker:{symbol:'circle',size:5,fill:BLUE},line:{style:'solid',fill:'none',width:0}},
  {name:'Perfect',xValues:[0,50000],values:[0,50000],marker:{symbol:'none'},line:{style:'dash',fill:'#333333',width:1.5}}
 ],
 xAxis:{visible:true,min:0,max:50000,majorUnit:10000,numberFormatCode:'$#,##0',title:{text:'Actual retail price ($)',textStyle:{typeface:FONT,fontSize:'16pt',color:INK}},textStyle:{typeface:FONT,fontSize:'14pt',color:INK},line:{style:'solid',fill:'#64748B',width:1},majorGridlines:null},
 yAxis:{visible:true,min:0,max:50000,majorUnit:10000,numberFormatCode:'$#,##0',title:{text:'Predicted retail price ($)',textStyle:{typeface:FONT,fontSize:'16pt',color:INK}},textStyle:{typeface:FONT,fontSize:'14pt',color:INK},line:{style:'solid',fill:'#64748B',width:1},majorGridlines:{style:'solid',fill:'#E2E6EB',width:.6}},
 chartFill:'#FFFFFF',plotAreaFill:'#FFFFFF',chartLine:{style:'solid',fill:'none',width:0},plotAreaLine:{style:'solid',fill:'none',width:0}
});applyPresentationChartFont(chart,{fontFamily:FONT});
table(s2,'test-comparison',[
 ['Test fit','Baseline','v1'],['R²',dec(fit.baseline.r_squared),dec(fit.v1.r_squared)],['RMSE',money(fit.baseline.rmse_dollars),money(fit.v1.rmse_dollars)]
],776,282,[208,120,120],[48,58,58]);
text(s2,'error-reduction',dec(fit.rmse_reduction_pct,1)+'% lower',786,478,420,54,29,true,BLUE);
text(s2,'error-label','typical price error (RMSE)',786,536,420,50,18);
text(s2,'source','Course-provided data. Exact dates unavailable. Forty auction lots remain separate.',48,667,1184,32,15,false,'#475569');
notes(s2,
 `Data: 240 rows with one car per row. Random training/test split with seed 42: 168/72. All source fields observed. No scaling, imputation, or test fitting. Sale_Price is the continuous dollar outcome. Accident yes=1/no=0.\n\nFull training adjusted R2=${comparison.full.training_adjusted_r_squared}. Reduced adjusted R2=${comparison.reduced.training_adjusted_r_squared}. Num_Owners full-model p=${comparison.optional_feature_full_model_p_value}. The selected v1 drops owners using training information only.\n\nBaseline guesses the training mean ${model.training_mean_sale_price} for every test car. Test baseline R2=${fit.baseline.r_squared}, RMSE=${fit.baseline.rmse_dollars}; v1 R2=${fit.v1.r_squared}, RMSE=${fit.v1.rmse_dollars}. RMSE reduction=100*(1-v1_RMSE/baseline_RMSE)=${fit.rmse_reduction_pct}%. R2 can be negative for the baseline because the training and test means differ.\n\nThe chart shows all 72 test observations for each method. Predictions in its editable workbook are rounded to cents; calculations use full precision. The diagonal shows perfect predictions. Coefficients and all p-values are in the linked coefficient table.`,
 ['outputs/model.json','outputs/coefficients.csv','outputs/training_model_comparison.json','outputs/test_metrics.json','outputs/test_predictions.csv']);

const s3=deck.slides.add();s3.background.fill='#FFFFFF';
text(s3,'headline','Model buying rule adds '+money(auction.profit_improvement_dollars)+' on this auction',48,30,1184,70,31,true);
text(s3,'rule','BUY if predicted retail price exceeds the bid plus $1,500. Otherwise PASS.',48,120,1184,36,19);
text(s3,'baseline','Baseline guesses '+money(model.training_mean_sale_price)+' for every car. v1 uses each car\'s profile.',48,164,1184,34,18);
table(s3,'auction-comparison',[
 ['Same 40 auction lots','Baseline','v1'],
 ['Cars bought',String(auction.baseline.cars_bought),String(auction.v1.cars_bought)],
 ['Money-losing purchases',String(auction.baseline.money_losing_cars_bought),String(auction.v1.money_losing_cars_bought)],
 ['Total realized profit',money(auction.baseline.total_profit_dollars),money(auction.v1.total_profit_dollars)]
],48,224,[584,300,300],[48,52,52,52],18);
text(s3,'example','Example: 45,000 miles, 4 years, 200 hp, no accident, bid $25,500.',48,466,1184,34,18);
text(s3,'example-result','Baseline: PASS. v1: BUY, with '+money(example.v1.predicted_retail_price)+' estimated retail and '+money(example.v1.predicted_margin)+' expected margin.',48,510,1184,55,18,true);
text(s3,'assumptions','Recorded bids, $1,500 preparation, no further costs or capital limits.',48,604,1184,34,17,false,'#475569');
text(s3,'scope','One retrospective auction. Later sale prices score decisions after buying rules are applied.',48,650,1184,34,16,false,'#475569');
notes(s3,
 `The comparison evaluates 40 lots separately from training and held-out retail fit. The baseline buys ${auction.baseline.cars_bought}, with ${auction.baseline.money_losing_cars_bought} losses, for profit ${auction.baseline.total_profit_dollars}. v1 buys ${auction.v1.cars_bought}, with ${auction.v1.money_losing_cars_bought} losses, for profit ${auction.v1.total_profit_dollars}. Improvement=${auction.v1.total_profit_dollars}-(${auction.baseline.total_profit_dollars})=${auction.profit_improvement_dollars}.\n\nFor a selected lot profit=Later_Sale_Price-Auction_Price-1500. Passed lots contribute zero. Negative profit is a loss, and both rules have zero break-even purchases. Decisions use point predictions with no extra safety buffer.\n\nBaseline purchase/preparation outlay is ${auction.baseline.purchase_and_preparation_outlay_dollars}; v1 outlay is ${auction.v1.purchase_and_preparation_outlay_dollars}. There is no equal-capital constraint in the assignment. Profit reflects one provided auction and should not be annualized as a guaranteed benefit.\n\nThe separate hypothetical example has mileage 45 thousand, age 4, hp 200, no accident, owners 2 (excluded from v1), and auction price 25500. All-in cost=27000. v1 predicted price=${example.v1.predicted_retail_price}, expected margin=${example.v1.predicted_margin}: BUY. Baseline expected margin=${example.baseline.predicted_margin}: PASS. There is no actual retail outcome for this hypothetical example.`,
 ['outputs/auction_summary.json','outputs/auction_decisions.csv','outputs/example_decision.json','config.json','regression/decision.py']);

for(const folder of ['.build','review','deliverables'])await fs.mkdir(path.join(work,folder),{recursive:true});
for(let i=0;i<deck.slides.items.length;i++){
 const blob=await deck.export({slide:deck.slides.getItem(i),format:'png',scale:1.25});
 await fs.writeFile(path.join(work,'review',`slide-${i+1}.png`),new Uint8Array(await blob.arrayBuffer()));
}
const candidate=path.join(work,'.build',`candidate-${rev}.pptx`);
await(await PresentationFile.exportPptx(deck)).save(candidate);
const final=path.join(work,'deliverables',`Regression_Reference_${rev}.pptx`);
await finalizePresentation({workspaceDir:work,candidatePath:candidate,finalPath:final,pythonExecutable:process.env.RUNTIME_PYTHON,
 integrityValidatorPath:path.join(skill,'container_tools/inspect_presentation_package_integrity.py'),layoutValidatorPath:path.join(skill,'container_tools/inspect_presentation_layout_geometry.py'),
 layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-bullet-geometry','--validate-heading-fit','--require-native-table-slide','2','--require-native-table-slide','3'],
 explicitTotalSlideCount:3,requiredNativeTableOwnerSlides:[2,3],requiredNativeChartOwnerSlides:[2],materializeLiteralChartWorkbooks:true,verifyArtifactToolImport:true,
 fontPolicy:{basis:'design',families:[FONT]},receiptPath:path.join(work,'.build',`validation-${rev}.json`)});
await fs.copyFile(final,path.join(repo,'presentation','Regression_Reference.pptx'));
console.log(JSON.stringify({final,slides:3}));
