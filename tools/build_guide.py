"""Create the calculation guide from saved model outputs, without refitting."""
import json
from pathlib import Path
from html import escape
from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, TableStyle, Spacer, PageBreak
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors

ROOT = Path(__file__).resolve().parents[1]
load = lambda name: json.loads((ROOT / "outputs" / name).read_text())
m, fit, auction, comparison, example = [load(n) for n in ["model.json", "test_metrics.json", "auction_summary.json", "training_model_comparison.json", "example_decision.json"]]
style = {
    "title": ParagraphStyle("title",fontName="Helvetica-Bold",fontSize=21,leading=25,spaceAfter=13),
    "h": ParagraphStyle("h",fontName="Helvetica-Bold",fontSize=12,leading=15,spaceBefore=9,spaceAfter=5),
    "body": ParagraphStyle("body",fontName="Helvetica",fontSize=10.3,leading=14,spaceAfter=8),
    "cell": ParagraphStyle("cell",fontName="Helvetica",fontSize=9.2,leading=12),
    "head": ParagraphStyle("head",fontName="Helvetica-Bold",fontSize=9.2,leading=12),
    "formula": ParagraphStyle("formula",fontName="Helvetica-Bold",fontSize=10,leading=14,spaceAfter=9,leftIndent=8,textColor=colors.HexColor("#245a7a")),
}
story=[]
def p(s,which="body"): story.append(Paragraph(s,style[which]))
def h(s): p(s,"h")
def f(s): p(escape(s),"formula")
def page(s,first=False):
    if not first: story.append(PageBreak())
    p(s,"title")
def table(rows,widths):
    cells=[[Paragraph(escape(str(x)),style["head" if i==0 else "cell"]) for x in row] for i,row in enumerate(rows)]
    t=Table(cells,colWidths=widths,repeatRows=1)
    t.setStyle(TableStyle([("GRID",(0,0),(-1,-1),.4,colors.HexColor("#ccd4db")),("BACKGROUND",(0,0),(-1,0),colors.HexColor("#edf1f4")),("VALIGN",(0,0),(-1,-1),"TOP"),("TOPPADDING",(0,0),(-1,-1),6),("BOTTOMPADDING",(0,0),(-1,-1),6)]))
    story.extend([t,Spacer(1,8)])

page("Used-car regression: calculation guide",True)
p("Frank Zhao. Companion to the title slide and two business slides. This reference explains the saved results; write your own final slide interpretation as required by the assignment.")
h("Business question and baseline")
p("The dealer wants to decide which auction cars to buy. Predict each car's retail sale price and buy only when it exceeds bid plus $1,500. The baseline predicts the training-set mean for every car. The model can change both the number and identity of purchases.")
h("Three separate uses of data")
table([["Dataset / split","Rows","Purpose"],["Retail training","168","Fit coefficients, baseline mean and full-versus-reduced choice"],["Retail test","72","Evaluate prediction after freezing v1"],["Separate auction","40","Evaluate purchase decisions and realized profit"]],[140,45,347])
f("240 x 70% = 168 training; 240 x 30% = 72 test")
p("The random seed is 42. Each sales row is one car. The period is the last year for retail sales and one recent auction for the lots; exact dates are unknown. The source is course-provided CSVs, whose original collection/generation method is unspecified. There are no missing values or imputed entries.")
h("Inputs and outcome")
p("Sale_Price is the retail dollar outcome. Mileage_K counts thousands of miles. Age_Years counts years. Horsepower counts hp. Accident is encoded yes=1 and no=0. Num_Owners is available but dropped from v1. Lot and sale_id are identifiers, and auction prices and later sale outcomes never become regression features.")
p("Unlike the clustering project, this is supervised regression: a numeric outcome is known for training observations. Inputs remain in original units so coefficients can be read directly. OLS includes an intercept.")

page("1. Model choice and coefficients")
table([["Training comparison","Adjusted R-squared"],["All five features",f"{comparison['full']['training_adjusted_r_squared']:.9f}"],["Without Num_Owners",f"{comparison['reduced']['training_adjusted_r_squared']:.9f}"]],[280,252])
p(f"Num_Owners has training p = <b>{comparison['optional_feature_full_model_p_value']:.6f}</b> in the full model. Removal slightly raises adjusted R-squared, so v1 keeps four inputs. The difference is small: the benefit is simplicity, not a large fit improvement. No test fit or auction profit is used to select the model.")
table([["Term","Coefficient ($)","p-value"],*[[r['term'],f"{r['coefficient']:.6f}",f"{r['p_value']:.4g}"] for r in m['coefficient_table']]],[180,180,172])
p("Interpret each coefficient while holding the other included inputs fixed. An extra 1,000 miles is associated with about $78 lower sale price. An extra year is associated with about $1,292 lower price. One more hp is associated with about $75 higher price. A recorded accident is associated with about $2,177 lower price. These are associations, not causal effects.")
c=m['coefficients']
f(f"Predicted price = {c['Intercept']:.6f} - {abs(c['Mileage_K']):.6f} x Mileage_K - {abs(c['Age_Years']):.6f} x Age_Years + {c['Horsepower']:.6f} x Horsepower - {abs(c['Accident']):.6f} x Accident_yes")
h("Training fit and inference")
p(f"Selected training R-squared is <b>{m['training_r_squared']:.9f}</b>, and adjusted R-squared is <b>{m['training_adjusted_r_squared']:.9f}</b>, shown as 0.870. There are 168 training rows, four input coefficients and one intercept: p=5 parameters and 168-5=163 residual degrees of freedom.")
f("Adjusted R2 = 1 - (1-R2) x (n-1)/(n-p)")
p("A coefficient's t statistic is coefficient/standard error. Its classical two-sided p-value comes from a t distribution with 163 degrees of freedom. The reported standard errors and intervals assume the specified linear model and usual independent, constant-variance errors. Post-selection p-values are exploratory. A high p-value for owners does not prove owners never matter.")
p("The intercept describes an all-zero-input car outside the observed range; it is mainly part of the equation. The training residual chart helps inspect whether prediction errors show obvious structure.")

page("2. Held-out fit: every comparison number")
p(f"The baseline is the mean of the <b>168 training prices</b>: <b>${m['training_mean_sale_price']:,.9f}</b>. Both methods then predict the same 72 held-out cars. The test set does not refit the intercept, select features or determine the baseline.")
table([["72 test cars","Baseline","v1"],["R-squared",f"{fit['baseline']['r_squared']:.9f}",f"{fit['v1']['r_squared']:.9f}"],["RMSE ($)",f"{fit['baseline']['rmse_dollars']:.9f}",f"{fit['v1']['rmse_dollars']:.9f}"],["Squared error sum ($ squared)",f"{fit['baseline']['sse_dollars_squared']:.3f}",f"{fit['v1']['sse_dollars_squared']:.3f}"]],[190,171,171])
f("R2 = 1 - sum((actual - prediction)^2) / sum((actual - test mean)^2)")
p("The baseline R-squared is slightly negative because its training-mean guess performs slightly worse than guessing the test mean. The test mean is only the metric reference; using it as the baseline prediction would leak held-out information.")
f("RMSE = sqrt(sum((actual - prediction)^2) / 72)")
f(f"Baseline: sqrt({fit['baseline']['sse_dollars_squared']:.6f} / 72) = ${fit['baseline']['rmse_dollars']:,.2f}")
f(f"v1: sqrt({fit['v1']['sse_dollars_squared']:.6f} / 72) = ${fit['v1']['rmse_dollars']:,.2f}")
f(f"RMSE reduction = 100 x (1 - {fit['v1']['rmse_dollars']:.6f}/{fit['baseline']['rmse_dollars']:.6f}) = {fit['rmse_reduction_pct']:.6f}%")
p("RMSE is a typical dollar prediction-error measure with extra weight on large errors. It is not an average profit, a maximum possible error or a guaranteed error bound. The slide rounds R-squared to three decimals and RMSE to whole dollars.")
h("Read the chart")
p("Each test car appears at actual price on the horizontal axis and predicted price on the vertical axis. A perfect prediction lies on the diagonal. The constant baseline forms a horizontal band at the training mean. v1 follows the price variation more closely. The native editable chart stores currency predictions rounded to cents; the metrics use full precision.")

page("3. Auction value: profit, losses and outlay")
p("Apply both frozen rules to the same 40 lots. For each selected car, profit equals Later_Sale_Price minus recorded winning bid minus $1,500. A passed car contributes zero. A negative result is a losing purchase; zero is break-even.")
f("BUY if predicted retail price > Auction_Price + 1,500; otherwise PASS")
f("Realized profit on a bought lot = Later_Sale_Price - Auction_Price - 1,500")
table([["Result","Baseline","v1"],*[ [label, str(auction['baseline'][key]) if 'dollars' not in key else f"${auction['baseline'][key]:,.0f}",str(auction['v1'][key]) if 'dollars' not in key else f"${auction['v1'][key]:,.0f}"] for label,key in [('Cars bought','cars_bought'),('Money-losing purchases','money_losing_cars_bought'),('Break-even purchases','break_even_cars_bought'),('Total realized profit','total_profit_dollars'),('Purchase plus preparation outlay','purchase_and_preparation_outlay_dollars')]]],[260,136,136])
f("Profit improvement = 15,800 - (-6,000) = $21,800")
p("Subtracting a negative baseline means v1 both avoids the baseline's $6,000 loss and earns $15,800. The improvement is $21,800 on this auction. It is not $21,800 per month. v1 still buys six losing cars.")
p("The baseline buys 14 cars and v1 buys 17, so their capital requirements differ: $254,800 versus $404,000, including preparation. The assigned comparison has no equal-budget constraint. The model's price accuracy and the buying rule jointly determine realized value.")
h("Backtest assumptions")
p("Each selected car can be acquired at its recorded winning bid. Preparation costs $1,500 per purchase. Retail proceeds equal the supplied later sale figure. The case includes no further costs, budget limit or capacity constraint. These are the assignment's evaluation assumptions; additional real-world costs or auction bidding effects could change profit.")
p("Later_Sale_Price never enters the buying decision. It scores that decision afterward. The 40 lots are a separate decision backtest, while the 72 held-out sales evaluate price prediction. Neither set chooses v1.")

page("4. Separate example and presentation preparation")
p("The example car has 45,000 miles (Mileage_K=45), age 4 years, 200 hp, no accident (indicator=0), and two owners. The price model ignores owners. Its bid is $25,500 and preparation costs $1,500, giving an all-in cost of $27,000.")
f(f"v1 price = {c['Intercept']:.6f} - {abs(c['Mileage_K']):.6f} x 45 - {abs(c['Age_Years']):.6f} x 4 + {c['Horsepower']:.6f} x 200 = ${example['v1']['predicted_retail_price']:,.6f}")
f(f"v1 expected margin = {example['v1']['predicted_retail_price']:.6f} - 25,500 - 1,500 = ${example['v1']['predicted_margin']:,.6f}: BUY")
f(f"Baseline expected margin = {m['training_mean_sale_price']:.6f} - 25,500 - 1,500 = ${example['baseline']['predicted_margin']:,.6f}: PASS")
p("The slide rounds v1 price to $28,083 and expected margin to $1,083. The example has no observed later sale price, so these are predictions rather than realized profit. It is not added to training.")
h("Submission and final wording")
p("The assignment requires one PDF containing a title slide with your name and repository link, followed by two business slides. It explicitly requires you to write the final slides. The supplied deck is a reference for understanding, editing and rehearsal; write your own final interpretation.")
table([["Question","Points to explain"],["Why drop owners?","High training p-value and a slight adjusted-R2 increase after removal; simpler v1."],["Why negative baseline R2?","The training mean differs from the test mean used in the R2 denominator."],["Why do six purchased cars lose money?","Predictions have errors and the assigned rule has no safety margin."],["Is $21,800 guaranteed?","It is the observed rule comparison on one provided auction, under stated assumptions."]],[170,362])
h("Trace any number")
p("outputs/coefficients.csv holds coefficients and p-values. training_model_comparison.json holds both training fits. test_metrics.json and test_predictions.csv hold held-out evaluation. auction_decisions.csv lists every buy/pass and profit; auction_summary.json totals them. example_decision.json holds the separate example. outputs/analysis.md explains all results.")
p("Repository: https://github.com/FrankZhao111/RegressionHW<br/>Model: python run_model.py<br/>Saved-model decision: python predict.py --car examples/new_car.json<br/>Tests: python -m unittest discover -s tests -v")

def footer(c,doc):
    c.setFont("Helvetica",8);c.setFillColor(colors.HexColor("#475569"))
    c.drawString(40,23,"Frank Zhao - Regression assignment calculation guide")
    c.drawRightString(572,23,str(doc.page))
out=ROOT/'presentation'/'Presenter_Guide.pdf'
SimpleDocTemplate(str(out),pagesize=(612,792),leftMargin=40,rightMargin=40,topMargin=40,bottomMargin=45,title="Used-car regression calculation guide",author="Frank Zhao reference materials").build(story,onFirstPage=footer,onLaterPages=footer)
print(out)
