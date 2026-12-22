"""Builds report.pdf from whatever is in figures/ and results/.

The notebook (diabetes_progression.ipynb) has to be run first so those folders exist. Then:
    .venv\\Scripts\\python make_report.py
"""
from pathlib import Path

import pandas as pd
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

AUTHOR = "Mihir Rayadurgam (x3mir324)"
DATE = "October 2026"
ROOT = Path(__file__).parent
FIG, RES = ROOT / "figures", ROOT / "results"

# fonts - Times for the text, Arial for the tables (Windows paths, so this only runs on Windows as-is)
FONTS = Path(r"C:\Windows\Fonts")
for name, f in [("Serif", "times.ttf"), ("Serif-Bold", "timesbd.ttf"), ("Serif-Italic", "timesi.ttf"),
                ("Serif-BoldItalic", "timesbi.ttf"), ("Sans", "arial.ttf"), ("Sans-Bold", "arialbd.ttf")]:
    pdfmetrics.registerFont(TTFont(name, str(FONTS / f)))
pdfmetrics.registerFontFamily("Serif", normal="Serif", bold="Serif-Bold", italic="Serif-Italic", boldItalic="Serif-BoldItalic")
pdfmetrics.registerFontFamily("Sans", normal="Sans", bold="Sans-Bold", italic="Sans", boldItalic="Sans-Bold")

INK = colors.HexColor("#1a1a1a")
ACCENT = colors.HexColor("#1f4e79")
RULE = colors.HexColor("#555555")
SHADE = colors.HexColor("#eef3f8")

body = ParagraphStyle("body", fontName="Serif", fontSize=10.5, leading=14.6, alignment=TA_JUSTIFY,
                      spaceAfter=6, textColor=INK)
bullet = ParagraphStyle("bullet", parent=body, leftIndent=14, bulletIndent=4, spaceAfter=3)
h1 = ParagraphStyle("h1", fontName="Serif-Bold", fontSize=14, leading=18, spaceBefore=12, spaceAfter=6, textColor=ACCENT)
h2 = ParagraphStyle("h2", fontName="Serif-Bold", fontSize=11.5, leading=15, spaceBefore=8, spaceAfter=4, textColor=INK)
title = ParagraphStyle("title", fontName="Serif-Bold", fontSize=19, leading=24, alignment=TA_CENTER, textColor=ACCENT)
subtitle = ParagraphStyle("subtitle", fontName="Serif-Italic", fontSize=12, leading=16, alignment=TA_CENTER, spaceBefore=4)
meta = ParagraphStyle("meta", fontName="Serif", fontSize=10.5, leading=14, alignment=TA_CENTER, spaceBefore=6)
abstract = ParagraphStyle("abstract", parent=body, fontSize=10, leading=13.8, leftIndent=1.2 * cm, rightIndent=1.2 * cm)
caption = ParagraphStyle("caption", fontName="Serif", fontSize=9, leading=11.5, alignment=TA_JUSTIFY,
                         spaceBefore=3, spaceAfter=10, textColor=colors.HexColor("#333333"))
cell = ParagraphStyle("cell", fontName="Sans", fontSize=8, leading=10)
cell_b = ParagraphStyle("cell_b", parent=cell, fontName="Sans-Bold")
ref = ParagraphStyle("ref", parent=body, fontSize=9.5, leading=12.5, leftIndent=14, firstLineIndent=-14, alignment=0)

W = A4[0] - 4.4 * cm  # usable text width
story = []
_fig_n = [0]  # running figure / table counters
_tab_n = [0]


def P(text, style=body):
    story.append(Paragraph(text, style))


def bullets(items):
    for t in items:
        story.append(Paragraph(t, bullet, bulletText="•"))


def figure(name, cap, width=1.0):
    path = FIG / f"{name}.png"
    w, h = PILImage.open(path).size
    width = W * width
    _fig_n[0] += 1
    story.append(KeepTogether([
        Image(str(path), width=width, height=width * h / w),
        Paragraph(f"<b>Figure {_fig_n[0]}.</b> {cap}", caption)]))


def table(header, rows, widths, cap, bold_rows=(), align_left_cols=1):
    _tab_n[0] += 1
    data = [[Paragraph(f"<b>{h}</b>", cell_b) for h in header]]
    for i, r in enumerate(rows):
        st = cell_b if i in bold_rows else cell
        data.append([Paragraph(str(v), st) for v in r])
    t = Table(data, colWidths=[w * cm for w in widths], repeatRows=1)
    style = [("LINEABOVE", (0, 0), (-1, 0), 1, RULE), ("LINEBELOW", (0, 0), (-1, 0), 0.6, RULE),
             ("LINEBELOW", (0, -1), (-1, -1), 1, RULE), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
             ("TOPPADDING", (0, 0), (-1, -1), 2.2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2)]
    for i in bold_rows:
        style.append(("BACKGROUND", (0, i + 1), (-1, i + 1), SHADE))
    t.setStyle(TableStyle(style))
    story.append(KeepTogether([Paragraph(f"<b>Table {_tab_n[0]}.</b> {cap}", caption), t, Spacer(1, 10)]))


def f(x, d=1):
    return f"{x:.{d}f}"


# load the csvs the notebook wrote
assoc = pd.read_csv(RES / "univariate_association.csv", index_col=0)
vif = pd.read_csv(RES / "vif.csv", index_col=0)["VIF"]
ols = pd.read_csv(RES / "ols_inference.csv", index_col=0)
c1 = pd.read_csv(RES / "coefficients_degree1.csv", index_col=0)
cvr = pd.read_csv(RES / "cv_results_linear.csv").set_index(["model", "feature_set"])
rep = pd.read_csv(RES / "repeated_cv_summary.csv", index_col=0)
test = pd.read_csv(RES / "test_results.csv").set_index(["model", "feature_set"])
pair = pd.read_csv(RES / "test_paired_bootstrap.csv").set_index(["model", "feature_set"])
cstat = pd.read_csv(RES / "coefficient_size.csv").set_index(["model", "feature_set"])

# ---- title page / abstract
story += [Spacer(1, 1.2 * cm),
          Paragraph("Predicting Diabetes Disease Progression", title),
          Paragraph("How feature engineering, model complexity and regularization affect OLS, Ridge and Lasso regression", subtitle),
          Paragraph(f"{AUTHOR} &nbsp;·&nbsp; {DATE}", meta),
          Spacer(1, 0.8 * cm)]
P("<b>Abstract</b>", ParagraphStyle("abs_h", parent=h2, alignment=TA_CENTER))
P("This report looks at how feature engineering, model complexity and regularization change how well ordinary least "
  "squares (OLS), Ridge and Lasso regression can predict diabetes progression one year after baseline. The data are "
  "scikit-learn's <i>load_diabetes</i> set: ten baseline measurements for 442 patients. I held out 20% of the patients "
  "as a test set, tuned every model with 10-fold cross-validation on the other 80%, and only looked at the test set at "
  "the very end. To see whether the conclusions hold up, I also ran a 50-split repeated nested cross-validation and "
  "computed bootstrap confidence intervals. A plain linear model on the original features explains roughly half of the "
  "variance (test R<super>2</super> = 0.45, RMSE 53.9, compared with 73.2 for just predicting the mean). Adding powers "
  "and interactions (65 to 285 terms) makes unregularized OLS overfit badly, with a cross-validated RMSE of 592 at "
  "degree 3. Ridge and Lasso avoid this and stay near the linear baseline, and Lasso ends up keeping only 16 to 27 terms. "
  "The expanded Lasso models had the lowest test error (50.5 to 50.7), but repeated cross-validation did not back this "
  "up, and Random Forest and Gradient Boosting did no better. BMI, log-triglycerides (s5) and blood pressure are the "
  "main predictors in every model. My overall reading is that the relationship is mostly additive and linear, that "
  "regularization only becomes essential once the number of parameters gets close to the number of patients, and that "
  "a degree-1 Lasso is the best compromise between accuracy and interpretability.", abstract)

# ---- 1. intro
P("1. Introduction", h1)
P("This is a regression problem. Given a patient's baseline measurements <b>x</b> ∈ ℝ<super>10</super>, the aim is a "
  "function <i>f</i> so that <i>ŷ</i> = <i>f</i>(<b>x</b>) estimates the disease-progression score <i>y</i> a year "
  "later. I was less interested in squeezing out the lowest possible error than in understanding how the way the "
  "features are <i>represented</i>, and the <i>kind of regularization</i> used, change what a model learns and how well "
  "it carries over to new patients. The analysis is organised around six questions:")
bullets(["Q1. Which baseline characteristics have the strongest statistical association with disease progression?",
         "Q2. How well can a linear model explain the variation in the target?",
         "Q3. Does regularization improve generalization when predictors are correlated?",
         "Q4. Do nonlinear models capture relationships that a linear model cannot?",
         "Q5. How sensitive are the conclusions to the choice of model?",
         "Q6. Which model provides the best balance between predictive accuracy and interpretability?"])
P("Section 2 covers the data and exploratory analysis and Section 3 the methods. Section 4 presents the results, "
  "Section 5 goes through the six questions one by one, and Section 6 comes back to the main question. Everything was "
  "done in the notebook <i>diabetes_progression.ipynb</i>, which accompanies this report.")

# ---- 2. data + EDA
P("2. Data and exploratory analysis", h1)
P("The dataset comes from Efron et al. (2004). It has 442 patients and 10 baseline features: age, sex, body-mass index "
  "(BMI), average blood pressure (BP) and six blood-serum measurements labelled s1 to s6. The target is a quantitative "
  "score of disease progression one year after baseline, ranging from 25 to 346. Nothing is missing. I loaded the "
  "features in their original units and left the standardization to the model pipelines (Section 3). So that the test "
  "set would stay unseen, <b>all of the exploratory analysis below was done on the 353 training patients only</b>.")
P("In the training set the target has mean 153.7 and standard deviation 78.1, and is slightly right-skewed (skewness "
  "0.42). Table 1 shows how each feature relates to the target and how much it overlaps with the other features.")
desc = {"age": "Age (years)", "sex": "Sex (binary)", "bmi": "Body-mass index", "bp": "Average blood pressure",
        "s1": "Total serum cholesterol", "s2": "LDL cholesterol", "s3": "HDL cholesterol",
        "s4": "Total cholesterol / HDL", "s5": "Log serum triglycerides", "s6": "Blood sugar"}
table(["Feature", "Description", "Pearson r", "Spearman ρ", "VIF"],
      [[k, desc[k], f(assoc.loc[k, "pearson_r"], 2), f(assoc.loc[k, "spearman_rho"], 2), f(vif[k], 1)] for k in assoc.index],
      [1.6, 5.2, 2.2, 2.2, 2.0],
      "Univariate association of each feature with the target (training set, sorted by |r|), and the variance inflation "
      "factor (VIF) from regressing each feature on the other nine. A VIF above 10 is usually taken as severe collinearity.")
P("Three things from the exploration ended up shaping the modelling:")
bullets([
    "<b>Several features are clearly related to the target.</b> BMI (r = 0.60), s5 (0.55), BP (0.44), s4 (0.43) and s6 "
    "(0.39) all go up with progression, and s3 goes down (−0.38; HDL is the \"good\" cholesterol). All of these have "
    "p &lt; 10<super>−13</super>. Sex on its own shows no association.",
    "<b>The serum measures are heavily collinear.</b> s1 and s2 correlate at r = 0.89, and s3 and s4 at −0.74. The VIFs "
    "for s1 (55) and s2 (36) mean the variance of their OLS coefficients is 36 to 55 times what it would be if they were "
    "uncorrelated with the rest. This is exactly the situation Ridge regression is meant for.",
    "<b>The relationships look mostly linear.</b> The LOWESS curves in Figure 2 are close to straight lines, with a bit "
    "of bend for BMI and s5. Pearson and Spearman coefficients are also very close, so there is no sign of a strong "
    "monotone nonlinearity."])
figure("eda_correlation", "Pearson correlations between the features and the target (training set). Note the strongly "
       "inter-correlated block s1 to s5.", width=0.62)
figure("eda_scatter", "Each feature plotted against the target, with a LOWESS smoother in red. The relationships are "
       "roughly linear, and strongest for BMI, s5 and BP.")

# ---- 3. methods
P("3. Methodology", h1)
P("3.1 Training and testing protocol", h2)
P("I split the data once at random (seed 42) into a training set D<sub>train</sub> of 353 patients (80%) and a test "
  "set D<sub>test</sub> of 89 patients (20%), with no overlap (D<sub>train</sub> ∩ D<sub>test</sub> = ∅). Exploration, "
  "hyperparameter tuning and model selection were all done on D<sub>train</sub> using 10-fold cross-validation (CV) "
  "with shuffling. After tuning, each model was refitted on the whole of D<sub>train</sub>, and D<sub>test</sub> was "
  "used once, for the final evaluation. Models were selected on root-mean-squared error (RMSE), and I also report "
  "R<super>2</super> and mean absolute error (MAE).")
P("3.2 Models", h2)
P("Every model is a scikit-learn pipeline of the form <i>standardize → [feature expansion] → standardize → "
  "estimator</i>. Scaling first keeps the powers and products numerically well behaved. Scaling again after the "
  "expansion puts every term on the same footing, so the penalty treats them equally and the coefficients can be "
  "compared. Since the whole pipeline is refitted inside each CV fold, nothing from the validation folds leaks into "
  "training.")
bullets([
    "<b>OLS</b> minimizes ||<i>y</i> − <i>Xβ</i>||<super>2</super> and has nothing to tune.",
    "<b>Ridge</b> adds an L2 penalty α||β||<sub>2</sub><super>2</super>. This pulls all coefficients towards zero and "
    "steadies them when the predictors are collinear. I searched 49 values of α between 10<super>−2</super> and "
    "10<super>4</super>.",
    "<b>Lasso</b> minimizes (1/2n)||<i>y</i> − <i>Xβ</i>||<super>2</super> + α||β||<sub>1</sub>. With the L1 penalty "
    "some coefficients become exactly zero, so Lasso also does feature selection. Here α was searched over 41 values "
    "between 10<super>−2</super> and 10<super>2</super>. (Because the objectives are scaled differently, the Ridge and "
    "Lasso α values can't be compared directly.)"])
P("For Q4 I also needed nonlinear models to compare against, so I fitted a Random Forest (300 trees, with a grid over "
  "max_features and min_samples_leaf) and Gradient Boosting (grid over the number of trees, learning rate and depth). "
  "Both were tuned with the same CV folds.")
P("3.3 Feature engineering", h2)
P("I built four nested feature sets of increasing size from the standardized features (Table 2). \"Powers + pairs\" "
  "is the set specified in the project brief. The full polynomial expansions of degree 2 and 3 were added to show what "
  "happens as the degree keeps going up. One detail: sex is binary, so sex<super>2</super> is just a linear function "
  "of sex and sex<super>3</super> adds nothing new. Ridge and Lasso don't mind this, and OLS deals with it through the "
  "minimum-norm solution, but it does need to be kept in mind when reading which terms were selected.")
table(["Feature set", "Terms", "Number of features"],
      [["Degree 1", "x<sub>i</sub>", "10"],
       ["Degree 2", "x<sub>i</sub>, x<sub>i</sub><super>2</super>, x<sub>i</sub>x<sub>j</sub>", "65"],
       ["Powers + pairs", "x<sub>i</sub>, x<sub>i</sub><super>2</super>, x<sub>i</sub><super>3</super>, x<sub>i</sub>x<sub>j</sub>", "75"],
       ["Degree 3", "all monomials up to degree 3 (adds x<sub>i</sub><super>2</super>x<sub>j</sub>, x<sub>i</sub>x<sub>j</sub>x<sub>k</sub>)", "285"]],
      [3.2, 9.0, 3.0], "The four feature sets. Each one contains the one before it.")
P("3.4 Robustness checks", h2)
P("One CV run gives a fairly noisy estimate, and the CV score of the chosen α is a little optimistic, since the same "
  "folds were used to pick it. To get around this I re-evaluated every model with 5-fold CV repeated 10 times (50 "
  "splits) on the training set, re-tuning α inside each outer training fold (i.e. nested CV). All models were scored "
  "on the same splits. On the test set, I used 2,000 bootstrap resamples of the test patients to get 95% confidence "
  "intervals for RMSE and for the paired differences in RMSE between models.")

# ---- 4. results
P("4. Results", h1)
P("4.1 Linear models on the original features", h2)
P(f"OLS on the standardized training features gives R<super>2</super> = 0.528 (adjusted 0.514; F-test "
  f"p &lt; 10<super>−49</super>), with a residual standard deviation of 54.4. The coefficients are in Table 3. Each one "
  f"is the change in predicted progression when that feature goes up by one standard deviation and the others stay fixed.")
table(["Feature", "Coefficient", "Std. error", "t", "p-value", "95% CI"],
      [[k, f(r.coef), f(r.std_err), f(r.t, 2), f"{r.p_value:.1e}", f"[{f(r.ci_low)}, {f(r.ci_high)}]"] for k, r in ols.iterrows()],
      [1.6, 2.2, 2.0, 1.6, 2.2, 3.6],
      "OLS on standardized features (training set), sorted by |t|. Shaded rows are significant at the 5% level.",
      bold_rows=tuple(i for i, p in enumerate(ols.p_value) if p < 0.05))
P("These partial effects look quite different from the univariate correlations. Sex had no association on its own, "
  "but it becomes significant once BMI, BP and the lipids are controlled for. s1 correlates weakly and positively with "
  "the target, yet it gets the largest negative coefficient (−44.4), and its confidence interval runs all the way from "
  "−87 to −2. That is typical of collinearity: with s2 and s4 also in the model, s1 is acting as a correction term and "
  "its coefficient is poorly pinned down.")
P("CV picked α = 1.0 for Ridge and α = 0.126 for Lasso. Table 4 and Figure 3 show what they do to the collinear "
  "coefficients. Ridge pulls the unstable s1/s2 pair in from −44/+25 to −35/+17. Lasso pulls it in further, to "
  "−28/+12, and also drops s3, which is largely redundant once s4 is in. The well-estimated coefficients for BMI, BP "
  "and sex hardly move. As for prediction, the three models are practically tied: CV RMSE 55.18 for OLS, 55.17 for "
  "Ridge and 55.16 for Lasso.")
table(["Feature", "OLS", "Ridge (α = 1)", "Lasso (α = 0.126)"],
      [[k, f(r.OLS), f(r.Ridge), f(r.Lasso) if abs(r.Lasso) > 1e-10 else "0 (dropped)"] for k, r in c1.iterrows()],
      [2.0, 3.0, 3.0, 3.6], "Standardized degree-1 coefficients for the three linear models, sorted by |OLS coefficient|.")
figure("coef_paths_deg1", "Coefficient paths on the original features. Ridge (left) shrinks everything gradually, while "
       "Lasso (right) drops coefficients to zero one after another. The dotted lines are the α values chosen by 10-fold CV.")

P("4.2 Feature engineering, complexity and overfitting", h2)
P("Table 5 has all twelve model/feature-set combinations, and Figure 4 plots training RMSE against cross-validated "
  "RMSE. Training error is how well a model fits patients it has already seen, while CV error estimates how it does on "
  "new ones. The gap between the two is a measure of overfitting.")
order_m, order_f = ["OLS", "Ridge", "Lasso"], ["Degree 1", "Degree 2", "Powers + pairs", "Degree 3"]
rows, best = [], cvr["cv_rmse"].idxmin()
for m in order_m:
    for fs in order_f:
        r = cvr.loc[(m, fs)]
        rows.append([m, fs, int(r.n_features), f(r.train_rmse), f"{r.cv_rmse:.1f} ({r.cv_rmse_sd:.1f})",
                     f(r.cv_r2, 3), "–" if pd.isna(r.alpha) else f"{r.alpha:.3g}", int(r.n_nonzero)])
table(["Model", "Feature set", "p", "Train RMSE", "CV RMSE (sd)", "CV R²", "α", "Non-zero β"], rows,
      [1.5, 2.6, 1.0, 1.9, 2.6, 1.6, 1.4, 1.9],
      "10-fold cross-validation results on the training set. The lowest CV RMSE is shaded.",
      bold_rows=(order_m.index(best[0]) * 4 + order_f.index(best[1]),))
figure("complexity_overfitting", "Training (dashed) and 10-fold CV (solid) RMSE as the feature set gets larger. "
       "Unregularized OLS overfits more and more and breaks down completely at degree 3 (CV RMSE 592, off the chart). "
       "Ridge and Lasso keep the gap small.")
P("A few things are clear from this:")
bullets([
    "<b>OLS overfits more as the degree goes up.</b> Its training RMSE drops from 53.6 to 27.4, but CV RMSE climbs from "
    "55.2 to 61.1, then 63.1, and finally 592 at degree 3, where 285 coefficients are being estimated from roughly 318 "
    "patients per fold. The size of the coefficient vector goes from 72 to 4.3 × 10<super>5</super> (Figure 5, left). "
    "In other words the model is fitting noise with huge coefficients that cancel each other out.",
    "<b>Regularization keeps this under control.</b> Ridge (CV RMSE 56.6 to 58.7) and Lasso (55.0 to 57.0) stay near "
    "the linear baseline at every degree. CV chooses a stronger penalty as the feature space grows (Ridge α goes "
    "1 → 100 → 562, Lasso α 0.13 → 3.2 → 5.0), and the overfitting gap never goes above 7.1 RMSE.",
    "<b>Lasso works better than Ridge here.</b> It beats Ridge on all three expanded sets while using only 16 of 65, "
    "27 of 75 and 16 of 285 terms (Figure 5, right). That fits with the signal being concentrated in a small number of "
    "terms. Ridge has to spread the weight across all 285 terms and shrink them hard, and that costs it some bias."])
figure("coef_size_sparsity", "Left: size of the coefficient vector (log scale) for each model and feature set. "
       "Right: how many of the available terms Lasso keeps.")
figure("lasso_selected_terms", "The largest Lasso coefficients for each expanded feature set (red = positive, "
       "blue = negative). The linear effects of BMI, s5, BP and s3 are still there. The new terms are mostly bmi², bmi³, "
       "bmi·bp, age·sex and a negative s5³, which suggests the triglyceride effect levels off at high values.")
P("The extra terms Lasso picks up point to some mild nonlinearity: BMI has a slightly convex effect, there is a "
  "BMI × BP interaction and an age × sex interaction, and the effect of s5 flattens out at high values. Their "
  "coefficients are small compared with the main effects, though. At degree 3 the largest term is "
  "sex<super>2</super>·bmi. Since sex<super>2</super> is just a re-coding of sex, this really amounts to a separate BMI "
  "slope for each sex, and it's a good example of how the expanded models get harder to read even when they are sparse.")

P("4.3 Nonlinear reference models", h2)
P(f"After tuning, the Random Forest (max_features 0.33, min_samples_leaf 5) and Gradient Boosting reached CV RMSE "
  f"{test.loc[('Random Forest', 'Original 10'), 'cv_rmse']:.1f} and "
  f"{test.loc[('Gradient Boosting', 'Original 10'), 'cv_rmse']:.1f} respectively (CV R<super>2</super> 0.45). That is a "
  f"little <i>worse</i> than the linear models, even though trees can represent any interaction. They also overfit "
  f"more, with training RMSE of 42 to 44.")

P("4.4 Robustness of the comparison", h2)
P("The repeated nested CV results are in Table 6 and Figure 7, and they change the ranking. Plain OLS on the original "
  "features now has the lowest mean RMSE, and none of the expanded or tree-based models beats it on more than 40% of "
  "the 50 splits. The top eight models are within about 2 RMSE of each other, which is small compared with the "
  "split-to-split standard deviation of around 4.")
rows = [[k, f"{r.mean_rmse:.1f} ({r.sd_rmse:.1f})", f"{r.diff_vs_OLS_d1:+.1f}", f"{r.share_of_splits_better_than_OLS_d1:.0%}"]
        for k, r in rep.iterrows()]
table(["Model | feature set", "Mean RMSE (sd)", "Δ vs OLS degree 1", "Splits better than OLS degree 1"], rows,
      [5.4, 3.2, 3.2, 3.8],
      "Repeated nested CV on the training set (5 folds × 10 repeats, with α re-tuned inside each fold).", bold_rows=(0,))
figure("repeated_cv_boxplot", "Held-out RMSE across the 50 repeated-CV splits, for models with mean RMSE under 100 "
       "(so OLS degree 3 is left out). The red line is OLS on the original features.", width=0.8)
P("The models don't fully agree on which features matter, either (Figure 8). BMI, s5 and BP are in the top five under "
  "all seven importance measures, but the collinear serum variables jump around: Ridge ranks s1 first, while the tree "
  "models put it eighth. This makes sense once you consider what each measure captures. Linear coefficients are "
  "<i>partial</i> effects, while impurity-based importance in trees follows the <i>marginal</i> association much more "
  "closely (Kendall τ = 0.82 with univariate |r|, compared with 0.29 with OLS |t|).")
figure("feature_rank_agreement", "Left: how each feature ranks under seven importance measures. Right: Kendall τ "
       "agreement between those rankings.")

P("4.5 Final evaluation on the test set", h2)
rows = []
for (m, fs), r in test.iterrows():
    d = pair.loc[(m, fs)] if (m, fs) in pair.index else None
    delta = "reference" if (m, fs) == ("OLS", "Degree 1") else f"{d.mean_diff:+.1f} [{d.ci_low:+.1f}, {d.ci_high:+.1f}]"
    rows.append([m, fs if fs != "-" else "–", "–" if pd.isna(r.cv_rmse) else f(r.cv_rmse),
                 f"{r.test_rmse:.1f} [{r.rmse_ci_low:.1f}, {r.rmse_ci_high:.1f}]", f(r.test_mae), f(r.test_r2, 3), delta])
table(["Model", "Features", "CV RMSE", "Test RMSE [95% CI]", "Test MAE", "Test R²", "Δ RMSE vs OLS d1 [95% CI]"], rows,
      [2.4, 2.3, 1.4, 3.1, 1.4, 1.4, 3.3],
      "Results on the 89-patient test set, sorted by test RMSE. Confidence intervals are from 2,000 bootstrap resamples. "
      "Δ is the paired difference from OLS on the original features (negative means better).",
      bold_rows=(0,))
P("On the test set the two expanded Lasso models come out on top (RMSE 50.5 and 50.7, R<super>2</super> 0.52). That is "
  "about 3.2 RMSE better than OLS, and the paired bootstrap interval only just excludes zero. All the reasonable models "
  "fall between 50.5 and 55.8, each test RMSE has a confidence interval roughly ±7 wide, and every one of them is far "
  "better than the mean baseline (73.2). Degree-3 OLS fails completely (RMSE 279, R<super>2</super> = −13.7). For most "
  "models the test error is a bit lower than the CV error. The test targets are less spread out than the training "
  "targets (sd 73.2 against 78.1), so this particular split seems to be a slightly easier one.")
P("This test-set advantage for the expanded Lasso doesn't match the repeated CV in Section 4.4, which uses 50 splits "
  "and four times as many patients. I put more trust in the repeated CV, and I think the test-set difference is most "
  "likely down to this particular split.")
figure("test_pred_vs_actual", "Predicted against actual progression on the test set. The first three models look very "
       "similar, while degree-3 OLS gives wild predictions.")
figure("residual_diagnostics", "Residual diagnostics for the degree-1 Lasso. The residuals are roughly normal, with mild "
       "heteroscedasticity: errors get larger as the predicted value increases (Breusch–Pagan p = 0.03).")

# ---- 5. research questions
P("5. Answers to the research questions", h1)
P("Q1. Which baseline characteristics are most strongly associated with progression?", h2)
P("BMI, log-triglycerides (s5) and blood pressure. They have the highest univariate correlations (0.60, 0.55 and "
  "0.44), are highly significant in the multivariable OLS model (p &lt; 0.001), rank in the top five under every "
  "importance measure, and are kept by Lasso at every polynomial degree. Sex only matters once the other features are "
  "adjusted for. The serum lipids s1 to s4 are related to the target too, but they are so collinear that their "
  "individual effects can't be separated reliably.")
P("Q2. How well can a linear model explain the variation in the target?", h2)
P("Roughly half of it. R<super>2</super> is 0.53 on the training data, 0.48 in cross-validation and 0.45 on the test "
  "set, with RMSE around 54 compared with a target standard deviation of about 78. The gap between training and CV "
  "error is small (1.6 RMSE), so the linear model isn't overfitting. The error that remains is information the ten "
  "baseline measurements simply don't contain.")
P("Q3. Does regularization improve generalization when predictors are correlated?", h2)
P("Not on the original ten features. OLS, Ridge and Lasso predict equally well (CV RMSE 55.2 for all three, and OLS "
  "is very slightly ahead in repeated CV). With 35 observations per parameter, collinearity makes the individual s1 "
  "and s2 coefficients unstable, but not the predictions, because those depend on a combination of s1 and s2 that is "
  "well determined. What regularization gives you on these features is <i>more stable, easier to interpret "
  "coefficients</i>, not better accuracy. On the expanded feature sets it is a different story: regularization keeps "
  "CV RMSE between 55 and 59, while OLS gets worse, going to 61, 63 and then 592. How much regularization helps depends "
  "on how many parameters there are relative to the number of observations.")
P("Q4. Do nonlinear models capture relationships that a linear model cannot?", h2)
P("Only to a small extent. Lasso picks up some plausible nonlinear terms (convex BMI, BMI × BP, age × sex and a "
  "saturating s5), and the expanded Lasso does best on the test set. But repeated nested CV puts it about 1.2 RMSE "
  "<i>behind</i> plain OLS, and the fully flexible Random Forest and Gradient Boosting models don't beat the linear "
  "model either. Whatever nonlinear structure there is, it is small compared with the noise, and 353 patients aren't "
  "enough to estimate it reliably.")
P("Q5. How sensitive are the conclusions to the choice of model?", h2)
P("Some conclusions hold no matter which model is used. Unregularized high-capacity models fail, every sensible model "
  "gets an RMSE between 51 and 57 (against 73 for the mean baseline), and BMI, s5 and BP are always the main "
  "predictors. Other conclusions are much shakier. The order of the competitive models changes between single CV, "
  "repeated CV and the test set, so a few RMSE points of difference on 89 test patients doesn't show that one model "
  "is better. How important the collinear serum measures and sex appear also depends on whether the model measures "
  "partial association (linear coefficients) or marginal association (tree importance).")
P("Q6. Which model offers the best balance of accuracy and interpretability?", h2)
P("<b>Lasso on the original ten features.</b> No evaluation could tell it apart from the best model (CV 55.2, repeated "
  "CV 55.5, test 53.7). It has nine standardized coefficients, drops the redundant s3, and stabilizes the s1/s2 "
  "coefficients that make OLS awkward to interpret. When confidence intervals and p-values are needed, OLS on the same "
  "features is the obvious companion. If its test-set advantage had been confirmed, the degree-2 Lasso (16 terms) would "
  "be my next choice. Repeated CV doesn't confirm it, though, and its terms are harder to interpret.")

# ---- 6. conclusion
P("6. Conclusion", h1)
P("<i>How do feature engineering, model complexity and regularization affect the ability of OLS, Ridge and Lasso to "
  "predict diabetes progression?</i> Feature engineering expands what a model <i>can</i> represent, and regularization "
  "controls how much of that extra capacity the data can actually <i>support</i>. For these 442 patients:")
bullets([
    "<b>Expanding the features without regularization hurts.</b> OLS error grows with the polynomial degree and blows "
    "up when the number of terms gets close to the sample size. This is the bias–variance trade-off in action.",
    "<b>Regularization makes expansion safe, but doesn't gain much.</b> Ridge and Lasso keep the expanded models close "
    "to the linear baseline and choose stronger penalties as the models get bigger. Lasso does slightly better than "
    "Ridge by keeping only a few dozen terms, which fits with a sparse signal.",
    "<b>The limit comes from the features, not from model flexibility.</b> Linear, polynomial and tree-based models all "
    "level off at R<super>2</super> ≈ 0.45 to 0.52. To predict better you would need more patients or more informative "
    "measurements, not more complicated functions of these ten."])
P("<b>Limitations.</b> The dataset is small, so every performance estimate is uncertain by several RMSE units, and the "
  "single test split happened to favour the expanded models. In the repeated CV the tree models' hyperparameters were "
  "kept fixed, which gives them a slight advantage, and they still didn't come out ahead. None of the associations "
  "here are causal, and the source doesn't say what units the target is in. Finally, polynomial expansion is only one "
  "way of modelling nonlinearity; splines or transformations based on domain knowledge might pick up more signal.")

P("References", h1)
for r in [
    "Efron, B., Hastie, T., Johnstone, I. and Tibshirani, R. (2004). Least angle regression. <i>Annals of Statistics</i>, 32(2), 407–499.",
    "Hastie, T., Tibshirani, R. and Friedman, J. (2009). <i>The Elements of Statistical Learning</i> (2nd ed.). Springer.",
    "Hoerl, A. E. and Kennard, R. W. (1970). Ridge regression: biased estimation for nonorthogonal problems. <i>Technometrics</i>, 12(1), 55–67.",
    "Pedregosa, F. et al. (2011). Scikit-learn: machine learning in Python. <i>Journal of Machine Learning Research</i>, 12, 2825–2830.",
    "Tibshirani, R. (1996). Regression shrinkage and selection via the lasso. <i>Journal of the Royal Statistical Society B</i>, 58(1), 267–288."]:
    P(r, ref)
P("<b>Reproducibility.</b> All results come from <i>diabetes_progression.ipynb</i> (Python 3.12, scikit-learn 1.9.1, "
  "random seed 42; package versions are in <i>requirements.txt</i>). Re-running the notebook regenerates every figure "
  "and table, and <i>make_report.py</i> then rebuilds this report from them.",
  ParagraphStyle("repro", parent=body, fontSize=9.5, leading=12.5))


# ---- page footer + build
def on_page(canvas, doc):
    canvas.saveState()
    canvas.setFont("Serif", 8.5)
    canvas.setFillColor(colors.HexColor("#666666"))
    if doc.page > 1:  # no running title on the cover page
        canvas.drawString(2.2 * cm, 1.2 * cm, "Predicting Diabetes Disease Progression")
    canvas.drawRightString(A4[0] - 2.2 * cm, 1.2 * cm, str(doc.page))
    canvas.restoreState()


doc = SimpleDocTemplate(str(ROOT / "report.pdf"), pagesize=A4, leftMargin=2.2 * cm, rightMargin=2.2 * cm,
                        topMargin=2.0 * cm, bottomMargin=2.0 * cm,
                        title="Predicting Diabetes Disease Progression", author=AUTHOR)
doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
print("wrote", ROOT / "report.pdf")
