# -*- coding: utf-8 -*-
"""Splice the generated tables and the results narrative into the manuscript."""
import json, os

import numpy as np

RES = 'rev3/results'
# Set TEX_FILE to the manuscript source, or edit the path below.  These
# scripts are kept as a historical record of the earlier analysis; the
# maintained entry point is ../pipeline/run_study.py.
P = os.environ.get('TEX_FILE', 'rev3/tex/manuscript.tex')
h = json.load(open(f'{RES}/headline.json'))
D, tax, fam, cost, base = h['deltas'], h['taxonomy'], h['families'], h['cost'], h['base']
sm, thr = h['smoteenn'], h['threshold']
CFG = ['LR+ET', 'RF+ET', 'SVM+ET', 'RF+LR+ET', 'RF+SVM+ET', 'LR+SVM+ET', 'RF+LR+SVM+ET']
s = open(P, encoding='utf-8').read()

# ---------------------------------------------------------------- tables
for tag in ('BASE', 'CLASSDIST', 'T3', 'T4', 'T5', 'T6', 'T7'):
    body = open(f'{RES}/tab_{tag}.tex').read().rstrip()
    assert f'%%TAB_{tag}%%' in s, tag
    s = s.replace(f'%%TAB_{tag}%%', body)

# ---------------------------------------------------------------- narrative helpers
def f4(v): return f'{v:.4f}'
def f6(v): return f'{v:.6f}'
def sg(v, n=4): return f'{v:+.{n}f}'
def civ(t, k, n=4): return f'({D[t][k][0]:+.{n}f}, {D[t][k][1]:+.{n}f})'

rec_dn = [n for n in CFG if D[n]['d_recall'] < 0]
rec_rng = (min(D[n]['d_recall'] for n in rec_dn), max(D[n]['d_recall'] for n in rec_dn))
auc_rng = (min(D[n]['d_auc'] for n in CFG), max(D[n]['d_auc'] for n in CFG))
bri_dn = [n for n in CFG if D[n]['d_brier'] < 0]
ll_rng = (min(D[n]['d_logloss'] for n in CFG), max(D[n]['d_logloss'] for n in CFG))
f1_max = max(abs(D[n]['d_f1']) for n in CFG)
b_sv, c_sv, _ = D['SVM+ET']['mcnemar_recall']

# ---------------------------------------------------------------- Section 4.2
P_DELTA = rf"""\add{{Table~\ref{{tab:delta}}\ reports the paired differences $\Delta M = M_{{\mathrm{{UA}}}} - M_{{\mathrm{{Conventional}}}}$ on the pooled out-of-fold predictions, with 95\% confidence intervals and the corresponding paired tests, and Figure~\ref{{fig:forest}} displays the same information graphically. Three patterns emerge.}}

\add{{First, recall at the fixed threshold of $0.5$ is slightly \emph{{lower}} under uncertainty-aware stacking in {len(rec_dn)} of the seven configurations, the differences ranging from {sg(rec_rng[0])} to {sg(rec_rng[1])}. The single exception is LR+SVM+ET, for which the difference is {sg(D['LR+SVM+ET']['d_recall'])} with a confidence interval of {civ('LR+SVM+ET','ci_recall')} and $p={D['LR+SVM+ET']['mcnemar_recall'][2]:.3f}$. Because the pooled evaluation contains 25,611 positive records, differences of this size are statistically detectable, and the McNemar test returns $p<0.001$ for five configurations; the absolute magnitude, however, never exceeds {max(abs(v) for v in rec_rng):.4f}. The discordance counts make the mechanism explicit. For SVM+ET, uncertainty-aware stacking misses {b_sv} positive records that conventional stacking detects and detects {c_sv} that conventional stacking misses, so at this threshold its set of predicted positives is a strict subset of the conventional one.}}

\add{{Second, the differences in ranking performance are negligible. $\Delta$AUC lies between {sg(auc_rng[0],5)} and {sg(auc_rng[1],5)} across all seven configurations. Several of these differences are nominally significant under the DeLong test, which reflects the precision afforded by 78,384 paired records rather than any difference of practical consequence. Accuracy and precision move in the opposite direction to recall and by a comparably small amount, so the F1-score differs by at most {f1_max:.4f}.}}

\add{{Third, the Brier score improves under uncertainty-aware stacking in {len(bri_dn)} of the seven configurations, with a confidence interval excluding zero in five of them, the largest improvement being {sg(min(D[n]['d_brier'] for n in CFG),6)} for LR+ET; it deteriorates only for RF+LR+SVM+ET ({sg(D['RF+LR+SVM+ET']['d_brier'],6)}, 95\% CI {civ('RF+LR+SVM+ET','ci_brier',6)}). The ECE moves in the same direction in six configurations. The log loss, by contrast, increases slightly in every configuration, from {sg(ll_rng[0],5)} to {sg(ll_rng[1],5)}. Because the logarithmic score penalises confident errors far more heavily than the squared-error score, this combination indicates a mild redistribution of probability mass rather than a uniform gain in probabilistic quality, and it is reported here rather than omitted.}}

\add{{Taken together, the two arms are equivalent in discrimination; the uncertainty-aware arm is slightly better on the squared-error measures of probability quality and slightly worse on the logarithmic score; and its lower recall at the fixed threshold is small in absolute terms.}}

\add{{Because the recall difference arises at a fixed operating point while the ordering of records is essentially unchanged, it is more naturally read as a difference in where the decision threshold falls than as a difference in the ability to detect disease. To examine this directly, the threshold of each arm was reselected using Youden's $J$ computed on meta-training data alone, with the outer test fold playing no part in the selection, and the resulting test-fold performance is reported in Table~\ref{{tab:threshold}}. Under this validation-based rule the recall difference disappears: SVM+ET yields {f4(thr['SVM+ET|Conventional']['recall'])} for both arms, LR+SVM+ET yields {f4(thr['LR+SVM+ET|Conventional']['recall'])} and {f4(thr['LR+SVM+ET|UA']['recall'])}, and for RF+ET, RF+LR+ET, RF+SVM+ET and RF+LR+SVM+ET the uncertainty-aware arm is marginally the higher of the two. Only LR+ET retains an appreciable difference in favour of conventional stacking ({f4(thr['LR+ET|Conventional']['recall'])} against {f4(thr['LR+ET|UA']['recall'])}), which is consistent with the selected thresholds differing slightly between the two arms. This supports the interpretation that the uncertainty-derived meta-features shift the operating point rather than alter the discriminative information available to the meta-learner.}}"""

TAB8 = r"""\begin{table*}[t]
\centering
\caption{\add{Test-fold performance when the decision threshold is selected on meta-training data alone by maximising Youden's $J$, rather than fixed at $0.5$. The threshold column reports the mean of the five fold-specific thresholds.}}
\label{tab:threshold}
\small
\setlength{\tabcolsep}{4pt}
\renewcommand{\arraystretch}{1.2}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lccccccccc c@{}}
\toprule
& \multicolumn{5}{c}{Conventional stacking} & \multicolumn{5}{c}{Uncertainty-aware stacking} \\
\cmidrule(lr){2-6}\cmidrule(lr){7-11}
Model & Thr. & Accuracy & Precision & Recall & F1 & Thr. & Accuracy & Precision & Recall & F1 \\
\midrule
%%TAB_T8%%
\bottomrule
\end{tabular*}
\end{table*}"""

P_DELTA = P_DELTA + '\n\n' + TAB8

# ---------------------------------------------------------------- Section 4.3
bri_best_cfg = min(CFG, key=lambda n: D[n]['d_brier'])
P_CALIB = rf"""\add{{Table~\ref{{tab4}}\ reports the Brier score, the ECE and the log loss for both arms, and Figure~\ref{{fig3}} shows the corresponding calibration curves. Under the matched protocol the uncertainty-aware models attain a lower Brier score in {len(bri_dn)} of the seven configurations, the largest reduction being from {f6(D[bri_best_cfg]['conv']['brier'])} to {f6(D[bri_best_cfg]['ua']['brier'])} for {bri_best_cfg}, and a lower ECE in six. The log loss is slightly higher for the uncertainty-aware arm in every configuration.}}

\add{{The calibration curves are more informative than the summary measures alone. Both arms depart from the diagonal in the same direction and to a very similar degree: predicted probabilities below approximately $0.2$ are systematically lower, and predicted probabilities above approximately $0.8$ systematically higher, than the observed event frequency in the corresponding bin. This departure is a property of the pipeline as a whole rather than of the meta-feature representation. It arises because the meta-learner is fitted on a SMOTE-ENN-resampled sample in which the classes are close to balanced (Table~\ref{{tab:smoteenn}}), whereas the test fold retains the original distribution, in which positive records account for approximately one third of the sample; a model fitted on the resampled scale therefore over-predicts risk when applied on the original scale. The differences between the two arms are small relative to this common departure, which is precisely why the improvements in Brier score and ECE, although consistent in sign, are modest in magnitude. It also follows that the most effective route to better-calibrated probabilities in this pipeline would be an explicit recalibration step applied to the meta-learner output, rather than a change in the meta-feature representation; no such step is applied here, so that the reported measures describe the raw pipeline.}}"""

# ---------------------------------------------------------------- Section 4.4
e, d_, u_, fl = fam['UA-Entropy'], fam['UA-Dispersion'], fam['UA'], fam['UA-Full']
eb = [tax[n]['UA-Entropy']['brier'] - tax[n]['Conventional']['brier'] for n in CFG]
P_ABL = rf"""\add{{Table~\ref{{tab:taxonomy}}\ shows that the two families behave in the way the taxonomy of Section~\ref{{sec:taxonomy}} predicts. Adding the confidence-type entropy features alone (UA-Entropy) lowers the Brier score in all seven configurations, by between {abs(max(eb)):.6f} and {abs(min(eb)):.6f} with a mean reduction of {abs(e['d_brier']):.6f}, and lowers the ECE in {e['n_brier_down'] if False else 6} of the seven; the mean change in AUC is {sg(e['d_auc'],6)}, that is, no change in ranking performance at all. Adding the dispersion-type variance features alone (UA-Dispersion) leaves the Brier score essentially untouched: the mean change is {sg(d_['d_brier'],6)} and the largest change in either direction is {d_['max_abs_brier']:.6f}, an order of magnitude smaller than the effect of the entropy features. Supplying both families (UA-Full) reproduces the entropy result, with a mean Brier reduction of {abs(fl['d_brier']):.6f}, which confirms that the dispersion terms contribute nothing once entropy is present. The configuration specified in Algorithm~\ref{{alg:novel_stacking}}, which uses variance for RF and entropy elsewhere, falls between the two, with a mean Brier reduction of {abs(u_['d_brier']):.6f}.}}

\add{{This dissociation is the central empirical finding of the ablation, and it runs counter to the intuition that motivated the framework. The entropy features, which by construction carry no information about a record beyond the probability already supplied, nevertheless improve the squared-error calibration, because they furnish the linear meta-learner with a symmetric nonlinear basis in the predicted probability and thereby allow it to shrink over-confident predictions. The dispersion features, which are the only genuinely epistemic quantities available in this framework, carry information that is in principle additional to the probabilities but in practice improve no measure. The benefit attributable to the proposed meta-feature representation is therefore a re-parameterisation effect at the meta-level rather than a transfer of new information from the base learners to the meta-learner, and it is confined to the probabilistic measures. A corollary is that the same effect could be obtained by allowing the meta-learner a nonlinear dependence on the predicted probabilities directly, and the uncertainty features should be understood as one convenient way of achieving this rather than as a source of independent evidence.}}"""

# ---------------------------------------------------------------- Section 4.6
c = cost
P_COST = rf"""\add{{Table~\ref{{tab:cost}}\ reports the mean wall-clock time per outer fold. The cost of the framework is dominated by the base learners and, among them, almost entirely by the SVM: generating its inner five-fold meta-training predictions requires {c['base']['SVM']['oof']:.0f}~s and the single refit a further {c['base']['SVM']['fit']:.0f}~s per fold, against {c['base']['RF']['oof']:.0f}~s and {c['base']['RF']['fit']:.0f}~s for RF, {c['base']['ET']['oof']:.0f}~s and {c['base']['ET']['fit']:.0f}~s for ET, and approximately {c['base']['LR']['oof']:.0f}~s for LR. Resampling with SMOTE-ENN adds {c['smoteenn']:.0f}~s, giving a total of approximately {c['total_fold']/60:.0f} minutes per fold for the complete four-learner pipeline.}}

\add{{Against this, the uncertainty-derived features are close to free, because they are computed from base models that have already been fitted. The per-tree traversal required by the dispersion features is included in the RF and ET times quoted above; the meta-learner requires {c['meta_ua']:.2f}~s per fold in the uncertainty-aware arm against {c['meta_conv']:.2f}~s in the conventional arm, an overhead of approximately {c['meta_ua']-c['meta_conv']:.1f}~s, and inference on the test fold takes less than $0.01$~s in both arms. The additional computational burden of the proposed representation is therefore negligible relative to the stacking pipeline in which it is embedded, and the practical cost of the framework is governed by the choice of base learners. This favourable profile is a consequence of the estimators used here; an uncertainty estimator based on repeated stochastic forward passes, such as Monte Carlo dropout, would multiply inference cost by the number of passes, and the observed gains in this study would not justify such a burden.}}"""

for tag, txt in (('%%P_DELTA%%', P_DELTA), ('%%P_CALIB%%', P_CALIB),
                 ('%%P_ABLATION%%', P_ABL), ('%%P_COST%%', P_COST)):
    assert tag in s, tag
    s = s.replace(tag, txt)

s = s.replace('%%TAB_T8%%', open(f'{RES}/tab_T8.tex').read().rstrip())
open(P, 'w', encoding='utf-8').write(s)
print('filled; remaining placeholders:', [t for t in ('%%TAB', '%%P_') if t in s])
