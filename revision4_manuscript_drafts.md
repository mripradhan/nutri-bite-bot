# Revision 4: manuscript and response-letter drafts for C1 and C2a

For: M, to edit and merge into `sn-article.tex` and the response letter. Drafted by G, 2026-12-29, from
`revision4_manuscript_handover.md` and the committed artifacts. The deployed model is the tuned ordinal
XGBoost; TabNet is the evaluated alternative.

**How to use this file**
- Every block in a `latex` fence is ready to paste. Prose around the fences is notes for M and is not for
  the paper.
- Every number in a fence is tagged `\lnum{<ledger id>}{<value>}`, and `python scripts/check_numbers.py` checks this
  file (it is in the ledger's `documents` list). To keep the tags in the paper, add to the preamble:
  `\newcommand{\lnum}[2]{#2}`.
- `[M: ...]` marks something M has to decide or fill in. `[CLINICIAN]` marks text that depends on the
  constraint-table sign-off.
- Section labels refer to the revision 3 manuscript (e.g. `subsec:tabnet`). Where a block replaces
  existing text, the text it replaces is named above it.

**Before pasting**
1. **Clinician sign-off on Table `tab:constraints`.** `[CLINICIAN]` If any direction changes, tuning
   and everything after it must be rerun, including every number in this file.
2. **Repeated CV of the deployed model against the rules: done** (2026-12-29, Section 3.2). The
   deployed configuration beats the rules on every target, so the abstract's "confirmed by repeated
   cross-validation" stays. Script: `clinical-models/deployed_vs_rules_cv.py`; results:
   `artifacts/models/reports/hpo/deployed_vs_rules_cv.json`.
3. **New references.** Seven are needed. Bibliography entries are in Section 6; check each against the
   publisher's page before submission.

---

## 1. Title, keywords, abstract and objectives

### 1.1 Title options
The current title, "A TabNet-Driven Deep Learning Framework for Disease-Based Dietary Portion
Recommendation", no longer fits. The deployed model is gradient boosting, not deep learning, and the
paper's claim is now that the framework does not depend on the classifier.

| | Title | Note |
|---|---|---|
| **A (recommended)** | An Architecture-Independent Framework for Disease-Based Dietary Portion Recommendation from Electronic Health Records | Follows plan decision 1. The claim is supported: two architectures give practically equivalent ceilings (Section 3.3). |
| B | From Outcome-Risk Prediction to Ingredient-Level Portion Ceilings: A Framework for Hypertension, Type 2 Diabetes and Chronic Kidney Disease | Names the conditions. Longer. |
| C | NutriBiteBot: A Monotone Outcome-Risk Framework for Ingredient-Level Dietary Portion Recommendation in Multimorbidity | Puts the new monotonicity guarantee in front. "Monotone" may read as jargon. |

```latex
\title[An Architecture-Independent Framework for Dietary Portion Recommendation]{An Architecture-Independent Framework for Disease-Based Dietary Portion Recommendation from Electronic Health Records}

\keywords{clinical decision support, ingredient-level nutrition, gradient boosting, monotonic constraints, machine learning, chronic kidney disease, type\,2 diabetes, hypertension}
```

### 1.2 Abstract, Results paragraph (model sentences only)
This replaces the sentence that begins "Four TabNet classifiers predict ..." and the sentences from
"Trained on up to 238,418 ..." to the end of the paragraph. The verifier sentences in between are M's
(C3) and are not redrafted here.

```latex
Four gradient-boosted ordinal classifiers (XGBoost), with per-target monotonic constraints, predict
clinically observed outcome-risk proxies (follow-up blood pressure, hyperkalaemia, acute kidney injury,
hyperglycaemia) used as stand-ins for sodium, potassium, protein and carbohydrate sensitivity; these are
not measured dietary responses.
[...]
Trained on up to 238,418 adult admissions from MIMIC-IV v3.1 (129,540--158,576 per target after
censoring) and tested on 74,663 admissions from 32,330 unseen patients, the classifiers reach a mean
macro-AUROC of 0.737 and macro-F1 of 0.443 (per target \lnum{m1_prot_xgb_f1}{0.414}--\lnum{m1_carb_xgb_f1}{0.513}),
exceeding deterministic guideline rules (macro-F1 0.349; paired 95\% confidence intervals exclude zero
, confirmed by repeated patient-grouped cross-validation). Absolute performance is modest, and
statistical superiority does not establish clinical adequacy. Under an equal-budget hyperparameter search
and repeated cross-validation, a tuned TabNet was not more accurate on any target, and the two models gave
practically equivalent portion ceilings. The gradient-boosted model is deployed because its predictions
are monotone in every constrained feature by construction (0\% of patients with a violation, against
\lnum{mono_tntuned_min_pct}{34.2}--\lnum{mono_tntuned_max_pct}{100.0}\% for the tuned TabNet).
```

Conclusions paragraph: replace "TabNet's attention masks give model-transparent feature attribution of
untested clinical fidelity" with:

```latex
Per-patient TreeSHAP attributions are provided with every prediction; their clinical fidelity is untested.
```

### 1.3 Study objectives, item (i)
Replaces objective (i) in `\subsection{Study objectives}`.

```latex
(i) develop four outcome-risk classifiers that predict clinically observed outcome-risk proxies (used as
stand-ins for per-nutrient sensitivity) from EHR-derived clinical features, with predictions that are
monotone in physiologically constrained features and a per-patient feature attribution, choosing the
classifier architecture by an equal-budget comparison of gradient boosting and TabNet;
```

---

## 2. Methods

### 2.1 Preprocessing and per-target monotonic constraints
Replaces all of `\subsection{Preprocessing and monotonic constraints}` (`subsec:preprocessing`),
including Equations `eq:isotonic_exp`, `eq:monotone_pos` and `eq:monotone_neg`. Update any reference
to the last two so it points to `eq:monotone`. The TabNet isotonic transform moves to Section 2.2, under
the comparator.

```latex
\subsection{Preprocessing and per-target monotonic constraints}
\label{subsec:preprocessing}

Missing laboratory values are imputed with the training median and all features are $z$-scored; both
transforms are fitted on training patients only.

Each outcome-risk proxy has its own monotonic constraints (Table~\ref{tab:constraints}). A constraint of
$+1$ on feature $j$ for target $k$ requires that a higher value of $j$, with every other feature fixed,
never lowers the predicted severity for $k$; $-1$ requires that it never raises it; $0$ leaves the
relation unconstrained. A feature is constrained only where the direction of its relation to the outcome
that the target measures is established, and is left unconstrained where that relation is ambiguous,
indirect or confounded in an inpatient cohort. Baseline blood pressure tracks follow-up blood
pressure~\cite{aha2017}. A higher baseline potassium, and reduced renal potassium excretion (higher
creatinine, lower eGFR), raise the risk of hyperkalaemia~\cite{kdigo2024}. Pre-existing reduced kidney
function is the main susceptibility factor for acute kidney injury~\cite{kdigo2012aki}. HbA1c and fasting
glucose predict later hyperglycaemia~\cite{ada2024}. BMI and serum sodium are unconstrained for every
target, and blood pressure is unconstrained for acute kidney injury because both hypotension and
hypertension raise its risk. The rationale for every cell, including each zero, is given in
Supplementary Table~S4.

Earlier versions of this work applied one direction vector to all four targets, which included directions
with no physiological basis for some of them (for example BMI for hyperkalaemia and serum sodium for
hyperglycaemia). Table~\ref{tab:constraints} replaces that vector throughout this revision.

\begin{table}[!t]
\renewcommand{\arraystretch}{1.2}
\caption{Per-target monotonic constraints. $+$: a higher value may only raise the predicted severity of
that target; $-$: may only lower it; 0: unconstrained. Age, sex and the comorbidity flags are
unconstrained for every target. Rationale and source for every cell: Supplementary Table~S4.}
\label{tab:constraints}
\centering
\footnotesize
\begin{tabular}{lcccc}
\toprule
\bfseries Feature & \bfseries \shortstack{Sodium\\(follow-up BP)} & \bfseries \shortstack{Potassium\\(hyperkalaemia)} &
\bfseries \shortstack{Protein\\(AKI)} & \bfseries \shortstack{Carbohydrate\\(hyperglycaemia)} \\
\midrule
SBP, DBP          & $+$ & 0   & 0   & 0 \\
Serum potassium   & 0   & $+$ & 0   & 0 \\
Creatinine        & 0   & $+$ & $+$ & 0 \\
eGFR              & 0   & $-$ & $-$ & 0 \\
HbA1c, FBS        & 0   & 0   & 0   & $+$ \\
BMI, serum sodium & 0   & 0   & 0   & 0 \\
\bottomrule
\end{tabular}
\end{table}

The constraints are a requirement on the model's \emph{output}: the severity score
(Eq.~\ref{eq:severity}) that sets the portion ceilings. For two patients $a$ and $b$ who differ only in a
feature $j$ with constraint $c_{kj}\in\{-1,0,+1\}$,
\begin{equation}
  c_{kj}\,(x_{a,j}-x_{b,j}) > 0 \implies s_k(\mathbf{x}_a) \ge s_k(\mathbf{x}_b).
  \label{eq:monotone}
\end{equation}
This requirement was made explicit in the present revision. Because creatinine and eGFR are constrained in
opposite directions wherever both are constrained, it also holds when the two move together, as they do
physiologically.

\textbf{Empirical check.} Whether a trained model meets Eq.~\ref{eq:monotone} is tested directly on its
predictions with individual conditional expectation curves. For each target and each constrained feature,
\lnum{mono_n_patients}{2,000} held-out test patients are drawn (fixed seed, after sorting by patient and
admission identifiers, so that every machine checks the same patients). The feature is swept over 25
evenly spaced values between its 1st and 99th percentile in the test set, with every other feature fixed,
and the calibrated severity $s_k$ is computed at each value. A patient has a violation if any step moves
$s_k$ against the required direction by more than $10^{-6}$. We report the percentage of patients with
at least one violation and the largest violation, on the 0--2 severity scale. A regression test fails if
the deployed model's violation rate rises above zero.
```

### 2.2 Outcome-risk models, tuning and calibration
Replaces `\subsection{TabNet architecture, training and calibration}` (`subsec:tabnet`) up to and
including the reliability figure. Keep `eq:prior_correct` only if other text cites it; the ordinal model
uses the logit shift below instead. The TabNet equations (`eq:sparsemax`, `eq:attribution`) can move to
the supplement. A short TabNet paragraph stays here.

`[M: regenerate fig:reliability from artifacts/models/reports/evaluation/reliability_carb_sensitivity.png
(the XGBoost version). The caption below is already worded for it.]`

```latex
\subsection{Outcome-risk models, tuning and calibration}
\label{subsec:tabnet}

\textbf{Deployed model: ordinal gradient boosting.} Each outcome-risk proxy is predicted by an ordinal
classifier built from two binary XGBoost models~\cite{chen2016xgboost}, which estimate
$P_1=P(y\ge1)$ and $P_2=P(y\ge2)$. Both use the scaled features with XGBoost's native monotone constraints
set from Table~\ref{tab:constraints}. The class probabilities are
\begin{equation}
  \mathbf{p} = \bigl[\,1-P_1,\; P_1-\min(P_1,P_2),\; \min(P_1,P_2)\,\bigr],
  \label{eq:ordinal}
\end{equation}
and the severity score of Eq.~\ref{eq:severity} reduces to $s = P_1 + \min(P_1,P_2)$. Each binary model
is monotone in every constrained feature, so $P_1$ and $P_2$ move in the required direction; their minimum
and their sum do too, which makes $s$ monotone by construction. A three-class softmax model with the same
native constraints does not have this property, because the constraint pushes every class score in the
same direction, and the expected severity can then move either way.

The models are trained on the training patients of cross-validation folds 1--4 (each target uses only its
labelled, uncensored admissions), with inverse-frequency class weights, and early-stopped on fold~0
(59,205 admissions), which is never used for evaluation. As in the previous version, the risk
\textbf{tier} shown to the user and used for the comparison with the rules is the argmax of the
class-balanced probabilities, because balanced training is what allows moderate- and high-risk patients
to be detected at all. The \textbf{severity score} that scales the portions uses calibrated
probabilities: the logit of each binary model is shifted by
\begin{equation}
  \delta_m = \operatorname{logit}(\pi_m) - \operatorname{logit}(\hat\pi_m), \qquad m\in\{1,2\},
  \label{eq:logit_shift}
\end{equation}
where $\pi_m$ is the training base rate of $y\ge m$ and $\hat\pi_m$ is the rate under the class weights.
A constant shift is monotone, so calibration preserves the guarantee. The guarantee covers the severity
score, which is the only model output that enters the portion engine; it does not cover the displayed
tier, which is an argmax.

\textbf{Comparator: TabNet.} TabNet~\cite{arik2021tabnet} selects features at each of $N_{\text{steps}}$
decision steps through a sparse attention mask, and the averaged masks give a per-patient attribution
(equations in the Supplementary Methods). It is trained under the same data split, class balancing and
prior correction (Eq.~\ref{eq:prior_correct}). TabNet has no native monotone constraints. In the previous
version of this work, each constrained input was replaced by an isotonic fit of that target's outcome
before entering the network; this transforms the \emph{inputs} and does not by itself make the
\emph{predictions} monotone. The hyperparameter search below was allowed to switch the transform on or
off.

\textbf{Hyperparameter search.} Both architectures are tuned with Optuna~\cite{akiba2019optuna} (TPE
sampler with a fixed seed; median pruning) under the same budget: 25 trials per target per architecture,
200 in total. Every trial is scored on the same three patient-grouped inner folds, built from training
patients only (seed 2000, distinct from the evaluation folds); the held-out test set is never used. The
objective is the mean macro-F1 over the inner folds, with balanced accuracy and macro one-vs-rest AUROC
recorded as secondary metrics. The search spaces are listed in Supplementary Table~S3. The budget is
smaller than is common for TabNet; we return to this in the Discussion.

\textbf{Final evaluation and statistics.} The best configuration of each architecture is evaluated by
repeated patient-grouped cross-validation on the training patients (3 repeats $\times$ 3 folds, giving 9
paired scores per target), and the saved tuned models are then scored once on the held-out test set. On
cross-validation, the two architectures are compared with the Nadeau--Bengio corrected resampled
$t$-test~\cite{nadeau2003inference}, which accounts for the overlap between training sets. On the test
set, per-class one-vs-rest AUROC is compared with DeLong's test~\cite{delong1988comparing}, and macro-F1
and balanced accuracy with a paired patient-level bootstrap (2,000 resamples). $p$-values are
Holm-adjusted~\cite{holm1979simple} within each family (cross-validation; test) over targets and metrics,
and every difference (XGBoost$-$TabNet) is reported with its 95\% confidence interval.

\textbf{Model selection.} The deployed architecture is chosen on three criteria: (1) its predictions meet
Eq.~\ref{eq:monotone} for every constrained feature, checked empirically; (2) its macro-F1 is not
significantly below the alternative's under the equal-budget comparison; and (3) it provides a per-patient
attribution at inference. These criteria were made explicit in this revision, in response to review, and
after the comparison had been run; they are reported as the basis of the choice, not as a pre-specified
protocol. The ordinal XGBoost meets all three (\S\ref{subsec:results_tabnet}); per-patient attributions
are computed with TreeSHAP~\cite{lundberg2020local}.

\textbf{Reproducibility.} The deployed models were rebuilt from the selected configurations with xgboost
3.2.0 on a laptop GPU (NVIDIA RTX~3050~Ti) and rebuild byte-identically on that machine; a rebuild on a
different GPU differed by up to 0.001 in macro-F1. All reported results are for the released models.
Training uses GPU acceleration where available; inference runs on CPU to match the Docker deployment.

\begin{figure}[!t]
    \centering
    \includegraphics[width=\columnwidth]{reliability_carb_sensitivity}
    \caption{Reliability curves for the carbohydrate proxy on the held-out test set, before and after the
    logit shift of Eq.~\ref{eq:logit_shift}, per outcome class. The class-balanced scores are
    over-confident; the shifted probabilities track the diagonal.}
    \label{fig:reliability}
\end{figure}
```

`[M: the old text quoted calibration error "0.004--0.008" and "calibrated 0.360 vs observed 0.348" for
TabNet. Those are gone. The new ECE values are in Section 3.1.]`

### 2.3 Edits to `\subsection{Model evaluation protocol}` (`subsec:evaluation`)
- First paragraph: "including the paired TabNet$-$rules difference" becomes "including the paired
  model$-$rules difference".
- **Second paragraph (5×5 repeated CV):** replace it with the block below.

```latex
As a check beyond the single fixed split, the deployed model and the guideline-rule baseline are also
compared by repeated patient-grouped cross-validation on the training patients only (never the held-out
test set). The deployed configuration's scores are those of the architecture comparison
(\S\ref{subsec:tabnet}): it is refitted on each of 3 repeats $\times$ 3 \texttt{StratifiedGroupKFold}
folds (stratified by comorbidity stratum, a different seed per repeat), and the rules are scored on the
same held-out folds, giving 9 paired scores per target. Mean and a $t$-distribution 95\% confidence
interval across the 9 folds are reported per target per metric. Because the training sets of different
folds overlap, the paired difference is also tested with the Nadeau--Bengio corrected resampled
$t$-test~\cite{nadeau2003inference}.
```

- "TabNet's robustness is further compared ..." becomes "The deployed model's robustness is further
  compared ...". Then replace "TabNet's continuous calibrated-probability response" with "the model's
  continuous calibrated-probability response", and "TabNet's median-imputation-based degradation" with
  "the model's median-imputation-based degradation".
- **Additional analyses (a):** replace "(a) *Gradient-boosting comparator.* ... same seeds and folds)."
  with the block below. In (c) and (d), replace "TabNet" with "the deployed model" and "TabNet, XGBoost
  and the rules" with "the deployed model, the tuned TabNet and the rules".

```latex
(a) \emph{Architecture comparison beyond accuracy.} The tuned TabNet and the deployed XGBoost are compared
on the portion ceilings they produce (3,000 test patients $\times$ 101 ingredients, against the ceilings
computed from the observed outcome levels, with a patient-cluster bootstrap CI on the difference), on the
stability of their attributions (mean Jaccard overlap of the top three features under Gaussian input noise
of 5\% of each feature's standard deviation), on faithfulness (the percentage of patients for whom
removing the three top-attributed features moves the prediction more than removing three random features),
and on single-patient CPU latency and model size.
```

---

## 3. Results

### 3.1 Deployed model vs guideline rules (replaces old Table 6 / `tab:tabnet_perf`)
Replaces `\subsection{TabNet vs.\ guideline-rule baseline on observed outcomes}` up to and including
`tab:tabnet_perf`. The label `subsec:results_tabnet` is kept, so cross-references still resolve.

```latex
\subsection{Deployed model vs.\ guideline-rule baseline on observed outcomes}
\label{subsec:results_tabnet}

On the 74,663-admission, 32,330-patient held-out test set, the deployed model outperforms the
deterministic guideline-rule baseline on macro-F1 and balanced accuracy for every target
(Table~\ref{tab:tabnet_perf}), and every 95\% confidence interval on the model$-$rules macro-F1 difference
excludes zero. Mean macro-F1 across targets is 0.443 for the model and 0.349 for the rules; mean
macro-AUROC is 0.737 (the rules produce no probabilities, so they have no AUROC). The largest gain is for
the carbohydrate proxy and the smallest for the potassium proxy. These are retrospective results on
observed-outcome proxies, not on dietary response.

\textbf{Statistical versus clinical significance.} Absolute performance is modest: per-target macro-F1 is
\lnum{m1_prot_xgb_f1}{0.414}--\lnum{m1_carb_xgb_f1}{0.513} and macro-AUROC
\lnum{m1_prot_xgb_auroc}{0.678}--\lnum{m1_carb_xgb_auroc}{0.780}. That the model is statistically better than a
simple deterministic baseline shows that it extracts more signal from the 14 features. It does not show
that its predictions are accurate enough to be clinically actionable, and we make no such claim. Nor can
we state what accuracy would make the downstream gram ceilings safe: that threshold can only be set against
dietitian-labelled or outcome-linked data, which this study does not have. Neither the learned model nor
the rules should be read as carrying a safety guarantee. What the learned component adds, as measured here,
is a continuous calibrated severity score, a smooth rather than step-function response near guideline
thresholds, and output that does not drift to a lower tier when inputs are missing
(\S\ref{subsec:robustness}). Calibration error falls from \lnum{m1_na_ece_bal}{0.100}--\lnum{m1_k_ece_bal}{0.162} for
the class-balanced scores to \lnum{m1_k_ece_cal}{0.010}--\lnum{m1_na_ece_cal}{0.029} after the logit shift. Reweighted to
the comorbidity mix of the Indian population, macro-F1 is \lnum{m1_na_india_f1}{0.442}, \lnum{m1_k_india_f1}{0.428},
\lnum{m1_prot_india_f1}{0.423} and \lnum{m1_carb_india_f1}{0.507}. Where the advantage over the rules is concentrated, and
where it is absent, is analysed in \S\ref{subsec:value}.

\begin{table}[!h]
\renewcommand{\arraystretch}{1.3}
\caption{Deployed model (ordinal XGBoost) vs.\ guideline-rule baseline on observed-outcome proxies,
held-out test set (point estimate [95\% patient-cluster-bootstrap CI], 1,000 resamples). $\Delta$ is the
paired model$-$rules macro-F1 difference. Rows are the four outcome-risk proxies
(\S\ref{subsec:dataset}). Rules have no output probabilities, so no AUROC is reported for that arm.}
\label{tab:tabnet_perf}
\centering
\scriptsize
\setlength{\tabcolsep}{2pt}
\begin{tabular}{lccccc}
\toprule
\bfseries Target &
\bfseries \shortstack{Model\\macro-F1} & \bfseries \shortstack{Rules\\macro-F1} &
\bfseries \shortstack{$\Delta$\\(95\% CI)} &
\bfseries \shortstack{Bal.\ acc.\\model / rules} &
\bfseries \shortstack{Model\\AUROC} \\
\midrule
\shortstack[l]{Sodium\\{\scriptsize $n$\,=\,\lnum{m1_na_n}{40,645}}} &
  \shortstack{\lnum{m1_na_xgb_f1}{0.420}\\{\scriptsize [\lnum{m1_na_xgb_f1_lo}{0.413}, \lnum{m1_na_xgb_f1_hi}{0.428}]}} &
  \shortstack{\lnum{m1_na_rules_f1}{0.371}\\{\scriptsize [\lnum{m1_na_rules_f1_lo}{0.361}, \lnum{m1_na_rules_f1_hi}{0.382}]}} &
  [+0.041, +0.057] & \lnum{m1_na_xgb_balacc}{0.518} / \lnum{m1_na_rules_balacc}{0.458} &
  \shortstack{\lnum{m1_na_xgb_auroc}{0.758}\\{\scriptsize [\lnum{m1_na_xgb_auroc_lo}{0.750}, \lnum{m1_na_xgb_auroc_hi}{0.765}]}} \\
\shortstack[l]{Potassium\\{\scriptsize $n$\,=\,\lnum{m1_k_n}{49,803}}} &
  \shortstack{\lnum{m1_k_xgb_f1}{0.424}\\{\scriptsize [\lnum{m1_k_xgb_f1_lo}{0.419}, \lnum{m1_k_xgb_f1_hi}{0.431}]}} &
  \shortstack{\lnum{m1_k_rules_f1}{0.386}\\{\scriptsize [\lnum{m1_k_rules_f1_lo}{0.380}, \lnum{m1_k_rules_f1_hi}{0.392}]}} &
  [+0.034, +0.043] & \lnum{m1_k_xgb_balacc}{0.488} / \lnum{m1_k_rules_balacc}{0.464} &
  \shortstack{\lnum{m1_k_xgb_auroc}{0.732}\\{\scriptsize [\lnum{m1_k_xgb_auroc_lo}{0.725}, \lnum{m1_k_xgb_auroc_hi}{0.739}]}} \\
\shortstack[l]{Protein\\{\scriptsize $n$\,=\,\lnum{m1_prot_n}{49,705}}} &
  \shortstack{\lnum{m1_prot_xgb_f1}{0.414}\\{\scriptsize [\lnum{m1_prot_xgb_f1_lo}{0.409}, \lnum{m1_prot_xgb_f1_hi}{0.420}]}} &
  \shortstack{\lnum{m1_prot_rules_f1}{0.321}\\{\scriptsize [\lnum{m1_prot_rules_f1_lo}{0.316}, \lnum{m1_prot_rules_f1_hi}{0.325}]}} &
  [+0.087, +0.100] & \lnum{m1_prot_xgb_balacc}{0.479} / \lnum{m1_prot_rules_balacc}{0.359} &
  \shortstack{\lnum{m1_prot_xgb_auroc}{0.678}\\{\scriptsize [\lnum{m1_prot_xgb_auroc_lo}{0.671}, \lnum{m1_prot_xgb_auroc_hi}{0.685}]}} \\
\shortstack[l]{Carbohydrate\\{\scriptsize $n$\,=\,\lnum{m1_carb_n}{49,530}}} &
  \shortstack{\lnum{m1_carb_xgb_f1}{0.513}\\{\scriptsize [\lnum{m1_carb_xgb_f1_lo}{0.507}, \lnum{m1_carb_xgb_f1_hi}{0.519}]}} &
  \shortstack{\lnum{m1_carb_rules_f1}{0.317}\\{\scriptsize [\lnum{m1_carb_rules_f1_lo}{0.312}, \lnum{m1_carb_rules_f1_hi}{0.322}]}} &
  [+0.189, +0.202] & \lnum{m1_carb_xgb_balacc}{0.538} / \lnum{m1_carb_rules_balacc}{0.425} &
  \shortstack{\lnum{m1_carb_xgb_auroc}{0.780}\\{\scriptsize [\lnum{m1_carb_xgb_auroc_lo}{0.774}, \lnum{m1_carb_xgb_auroc_hi}{0.785}]}} \\
\midrule
\bfseries Mean & \bfseries 0.443 & \bfseries 0.349 & & & \bfseries 0.737 \\
\bottomrule
\end{tabular}
\end{table}
\FloatBarrier
```

`[M: the revision 3 text said TabNet beat the rules on linear kappa for every target, with the protein
quadratic kappa as an exception. Kappa for the deployed model is in summary.json (cohen_kappa,
quadratic_kappa). Either add those two columns, or drop kappa from the text and from the metric list in
subsec:evaluation.]`

### 3.2 Repeated cross-validation against the rules
Replaces `\textbf{Repeated cross-validation.}` and `tab:repeated_cv`. The revision 3 table was 5×5
for TabNet; this one is 3×3 for the deployed configuration, on the folds of the architecture comparison.

```latex
\textbf{Repeated cross-validation.} Repeated patient-grouped cross-validation on the training patients
(3 repeats $\times$ 3 folds; the held-out test set was never used for this check) confirms that the
single-split result is not an artefact of one particular split (Table~\ref{tab:repeated_cv}). The
deployed configuration's mean macro-F1 exceeds the rules' on every target, every 95\% CI on the paired
difference excludes zero, including after the Nadeau--Bengio correction ($p<0.001$ for every target),
and the means closely track the test-set estimates in Table~\ref{tab:tabnet_perf}. The same holds for
balanced accuracy (paired differences +\lnum{rcv_na_balacc_diff}{0.051}, +\lnum{rcv_k_balacc_diff}{0.020}, +\lnum{rcv_prot_balacc_diff}{0.125} and +\lnum{rcv_carb_balacc_diff}{0.106} for the
sodium, potassium, protein and carbohydrate proxies; corrected $p<0.001$).

\begin{table}[!h]
\renewcommand{\arraystretch}{1.3}
\caption{3$\times$3 repeated patient-grouped cross-validation, deployed configuration vs.\ guideline
rules (training patients only; 9 paired folds per target), by outcome-risk proxy: mean macro-F1
[95\% CI across folds].
$\Delta$: paired model$-$rules difference, with a $t$-distribution CI and with the Nadeau--Bengio
corrected CI.}
\label{tab:repeated_cv}
\centering
\small
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lcccc}
\toprule
\bfseries Target & \bfseries Model & \bfseries Rules & \bfseries $\Delta$ (95\% CI) & \bfseries \shortstack{$\Delta$ (95\% CI,\\corrected)} \\
\midrule
Sodium & \lnum{rcv_na_f1_model}{0.416}\,[\lnum{rcv_na_f1_model_lo}{0.412},\,\lnum{rcv_na_f1_model_hi}{0.420}] & \lnum{rcv_na_f1_rules}{0.369}\,[\lnum{rcv_na_f1_rules_lo}{0.365},\,\lnum{rcv_na_f1_rules_hi}{0.373}] & [+\lnum{rcv_na_f1_diff_lo}{0.043},\,+\lnum{rcv_na_f1_diff_hi}{0.050}] & [+\lnum{rcv_na_f1_nb_lo}{0.039},\,+\lnum{rcv_na_f1_nb_hi}{0.055}] \\
Potassium & \lnum{rcv_k_f1_model}{0.422}\,[\lnum{rcv_k_f1_model_lo}{0.420},\,\lnum{rcv_k_f1_model_hi}{0.424}] & \lnum{rcv_k_f1_rules}{0.386}\,[\lnum{rcv_k_f1_rules_lo}{0.384},\,\lnum{rcv_k_f1_rules_hi}{0.388}] & [+\lnum{rcv_k_f1_diff_lo}{0.034},\,+\lnum{rcv_k_f1_diff_hi}{0.038}] & [+\lnum{rcv_k_f1_nb_lo}{0.032},\,+\lnum{rcv_k_f1_nb_hi}{0.040}] \\
Protein & \lnum{rcv_prot_f1_model}{0.419}\,[\lnum{rcv_prot_f1_model_lo}{0.417},\,\lnum{rcv_prot_f1_model_hi}{0.421}] & \lnum{rcv_prot_f1_rules}{0.320}\,[\lnum{rcv_prot_f1_rules_lo}{0.319},\,\lnum{rcv_prot_f1_rules_hi}{0.321}] & [+\lnum{rcv_prot_f1_diff_lo}{0.096},\,+\lnum{rcv_prot_f1_diff_hi}{0.102}] & [+\lnum{rcv_prot_f1_nb_lo}{0.093},\,+\lnum{rcv_prot_f1_nb_hi}{0.105}] \\
Carbohydrate & \lnum{rcv_carb_f1_model}{0.507}\,[\lnum{rcv_carb_f1_model_lo}{0.505},\,\lnum{rcv_carb_f1_model_hi}{0.509}] & \lnum{rcv_carb_f1_rules}{0.319}\,[\lnum{rcv_carb_f1_rules_lo}{0.317},\,\lnum{rcv_carb_f1_rules_hi}{0.321}] & [+\lnum{rcv_carb_f1_diff_lo}{0.188},\,+\lnum{rcv_carb_f1_diff_hi}{0.189}] & [+\lnum{rcv_carb_f1_nb_lo}{0.187},\,+\lnum{rcv_carb_f1_nb_hi}{0.190}] \\
\bottomrule
\end{tabular}
\end{table}
\FloatBarrier
```

### 3.3 Equal-budget comparison with TabNet (replaces `tab:gbm` and the paragraph before it)
Replaces `\textbf{Gradient-boosting comparison.} ...`, which ends "... results in this paper are for the
deployed model.", together with `tab:gbm`. The exploratory fold-0 TabNet tuning study in that paragraph
is superseded by the systematic search and should be deleted.

```latex
\subsection{Equal-budget comparison with TabNet}
\label{subsec:arch_compare}

Under the same search budget, the best mean inner-fold macro-F1 was
\lnum{hpo_na_tabnet_best}{0.401}/\lnum{hpo_na_xgboost_best}{0.418} (TabNet/XGBoost) for the sodium proxy,
\lnum{hpo_k_tabnet_best}{0.416}/\lnum{hpo_k_xgboost_best}{0.422} for potassium,
\lnum{hpo_prot_tabnet_best}{0.408}/\lnum{hpo_prot_xgboost_best}{0.419} for protein and
\lnum{hpo_carb_tabnet_best}{0.503}/\lnum{hpo_carb_xgboost_best}{0.507} for carbohydrate (Supplementary Table~S3). TabNet's
search kept the isotonic input transform for the sodium and potassium proxies and turned it off for
protein and carbohydrate.

In the final evaluation (Table~\ref{tab:gbm}), XGBoost had equal or higher macro-F1 than TabNet on every
target. The differences were small (\lnum{cmp_carb_test_f1_diff}{0.005}--\lnum{cmp_na_test_f1_diff}{0.032} on
the test set). After Holm correction they were significant on both cross-validation and the test set for
the sodium proxy, and on the test set only for potassium and protein; for carbohydrate they were not
significant on either. No target gave TabNet a significant macro-F1 advantage.

Of the 12 per-class DeLong tests, XGBoost had a significantly higher AUROC on 7, a lower one on 1, and no
difference on 4. The exception is the protein proxy, where TabNet separated the high-risk class better
(high-vs-rest AUROC \lnum{cmp_prot_test_auchigh_tabnet}{0.657} vs \lnum{cmp_prot_test_auchigh_xgb}{0.611}, difference
$\lnum{cmp_prot_test_auchigh_diff}{-0.046}$ [$\lnum{cmp_prot_test_auchigh_lo}{-0.061}$, $\lnum{cmp_prot_test_auchigh_hi}{-0.031}$],
$p_\text{Holm}<0.001$), had the higher cross-validated macro-AUROC (\lnum{cmp_prot_cv_auroc_tabnet}{0.698} vs
\lnum{cmp_prot_cv_auroc_xgb}{0.678}, $p_\text{Holm}=\lnum{cmp_prot_cv_auroc_pholm}{0.001}$) and the higher balanced accuracy
(difference $\lnum{cmp_prot_cv_balacc_diff}{-0.022}$ on cross-validation, $p_\text{Holm}=\lnum{cmp_prot_cv_balacc_pholm}{0.001}$;
$\lnum{cmp_prot_test_balacc_diff}{-0.020}$ on the test set, $p_\text{Holm}=\lnum{cmp_prot_test_balacc_pholm}{0.007}$). For the
protein proxy the choice is therefore a trade-off: XGBoost has the higher macro-F1, and TabNet detects
high-risk patients better. For the potassium proxy, XGBoost also had the higher test-set balanced accuracy
(+\lnum{cmp_k_test_balacc_diff}{0.010} [\lnum{cmp_k_test_balacc_lo}{0.004}, \lnum{cmp_k_test_balacc_hi}{0.016}],
$p_\text{Holm}=\lnum{cmp_k_test_balacc_pholm}{0.007}$); balanced accuracy did not differ significantly elsewhere.

\textbf{Downstream equivalence.} The two architectures produce practically the same portion ceilings.
Against the ceilings computed from observed outcome levels (3,000 test patients $\times$ 101
ingredients), \lnum{td_ceil_tabnet_within25}{79.1}\% of TabNet's ceilings and \lnum{t9_xgboost_within25}{79.3}\% of XGBoost's
were within $\pm25\%$ (difference \lnum{td_ceil_diff}{0.16} percentage points
[$\lnum{td_ceil_diff_lo}{-0.05}$, \lnum{td_ceil_diff_hi}{0.35}], not significant), and
\lnum{td_ceil_model_vs_model_within25}{98.7}\% of the two models' ceilings were within $\pm25\%$ of each other.
Neither model allowed a food that the observed-outcome ceiling would exclude.

\textbf{Explanations and cost.} TabNet's attributions were more stable under input noise on every target
(top-3 Jaccard overlap \lnum{td_na_tabnet_stab}{0.945}, \lnum{td_k_tabnet_stab}{0.904}, \lnum{td_prot_tabnet_stab}{0.909} and
\lnum{td_carb_tabnet_stab}{0.988} for the sodium, potassium, protein and carbohydrate proxies, against
\lnum{td_na_xgb_stab}{0.904}, \lnum{td_k_xgb_stab}{0.876}, \lnum{td_prot_xgb_stab}{0.863} and \lnum{td_carb_xgb_stab}{0.851} for
TreeSHAP). TreeSHAP was more faithful to the model on three of four targets: removing the three
top-attributed features moved the prediction more than removing three random ones for
\lnum{td_na_xgb_faith}{88.5}\%, \lnum{td_k_xgb_faith}{70.9}\%, \lnum{td_prot_xgb_faith}{75.9}\% and \lnum{td_carb_xgb_faith}{79.6}\%
of patients, against \lnum{td_na_tabnet_faith}{86.4}\%, \lnum{td_k_tabnet_faith}{63.3}\%, \lnum{td_prot_tabnet_faith}{70.2}\%
and \lnum{td_carb_tabnet_faith}{85.7}\% for TabNet's attention. On one CPU thread of an Intel Core i7-12700H, a
prediction for all four targets took a median of \lnum{td_lat_xgb_ms}{21.8}\,ms for XGBoost and
\lnum{td_lat_tabnet_ms}{27.2}\,ms for TabNet, and \lnum{td_lat_xgb_attr_ms}{170.8}\,ms and
\lnum{td_lat_tabnet_attr_ms}{52.8}\,ms with attributions; the XGBoost models occupy 63.3\,MB and the TabNet
models 0.99\,MB. Both attribution methods measure fidelity to the model, not clinical correctness.

\begin{table}[!t]
\renewcommand{\arraystretch}{1.3}
\caption{Tuned TabNet vs.\ tuned XGBoost under an equal search budget: macro-F1. CV: mean of 9 paired
scores from 3$\times$3 repeated patient-grouped cross-validation on training patients
(Nadeau--Bengio corrected $t$-test). Test: held-out test set (paired patient-level bootstrap, 2,000
resamples). $\Delta$ = XGBoost$-$TabNet [95\% CI]; $p$ Holm-adjusted within each family. Full results
for balanced accuracy and AUROC: Supplementary Table~S5.}
\label{tab:gbm}
\centering
\small
\begin{tabular}{llcccc}
\toprule
\bfseries Target & \bfseries Set & \bfseries TabNet & \bfseries XGBoost & \bfseries $\Delta$ [95\% CI] & \bfseries $p_\text{Holm}$ \\
\midrule
Sodium proxy & CV & \lnum{cmp_na_cv_f1_tabnet}{0.394} & \lnum{cmp_na_cv_f1_xgb}{0.416} & +\lnum{cmp_na_cv_f1_diff}{0.022} [\lnum{cmp_na_cv_f1_lo}{0.013}, \lnum{cmp_na_cv_f1_hi}{0.031}] & \lnum{cmp_na_cv_f1_pholm}{0.005} \\
 & Test & \lnum{cmp_na_test_f1_tabnet}{0.389} & \lnum{cmp_na_test_f1_xgb}{0.420} & +\lnum{cmp_na_test_f1_diff}{0.032} [\lnum{cmp_na_test_f1_lo}{0.026}, \lnum{cmp_na_test_f1_hi}{0.037}] & \lnum{cmp_na_test_f1_pholm}{0.007} \\
\addlinespace
Potassium proxy & CV & \lnum{cmp_k_cv_f1_tabnet}{0.411} & \lnum{cmp_k_cv_f1_xgb}{0.422} & +\lnum{cmp_k_cv_f1_diff}{0.011} [\lnum{cmp_k_cv_f1_lo}{0.003}, \lnum{cmp_k_cv_f1_hi}{0.019}] & \lnum{cmp_k_cv_f1_pholm}{0.083} \\
 & Test & \lnum{cmp_k_test_f1_tabnet}{0.414} & \lnum{cmp_k_test_f1_xgb}{0.424} & +\lnum{cmp_k_test_f1_diff}{0.010} [\lnum{cmp_k_test_f1_lo}{0.006}, \lnum{cmp_k_test_f1_hi}{0.014}] & \lnum{cmp_k_test_f1_pholm}{0.007} \\
\addlinespace
Protein proxy & CV & \lnum{cmp_prot_cv_f1_tabnet}{0.405} & \lnum{cmp_prot_cv_f1_xgb}{0.419} & +\lnum{cmp_prot_cv_f1_diff}{0.014} [$\lnum{cmp_prot_cv_f1_lo}{-0.000}$, \lnum{cmp_prot_cv_f1_hi}{0.028}] & \lnum{cmp_prot_cv_f1_pholm}{0.323} \\
 & Test & \lnum{cmp_prot_test_f1_tabnet}{0.405} & \lnum{cmp_prot_test_f1_xgb}{0.414} & +\lnum{cmp_prot_test_f1_diff}{0.010} [\lnum{cmp_prot_test_f1_lo}{0.006}, \lnum{cmp_prot_test_f1_hi}{0.013}] & \lnum{cmp_prot_test_f1_pholm}{0.007} \\
\addlinespace
Carbohydrate proxy & CV & \lnum{cmp_carb_cv_f1_tabnet}{0.502} & \lnum{cmp_carb_cv_f1_xgb}{0.507} & +\lnum{cmp_carb_cv_f1_diff}{0.005} [$\lnum{cmp_carb_cv_f1_lo}{-0.003}$, \lnum{cmp_carb_cv_f1_hi}{0.013}] & \lnum{cmp_carb_cv_f1_pholm}{0.757} \\
 & Test & \lnum{cmp_carb_test_f1_tabnet}{0.508} & \lnum{cmp_carb_test_f1_xgb}{0.513} & +\lnum{cmp_carb_test_f1_diff}{0.005} [\lnum{cmp_carb_test_f1_lo}{0.001}, \lnum{cmp_carb_test_f1_hi}{0.009}] & \lnum{cmp_carb_test_f1_pholm}{0.150} \\
\bottomrule
\end{tabular}
\end{table}
\FloatBarrier
```

`[M: "Supplementary Table S5" is r4_model_comparison.tex; renumber to match the supplement. The CV
upper bound for the protein proxy prints as -0.000 (the interval just touches zero), which is why
p_Holm is 0.323.]`

### 3.4 Monotonicity of the predictions (new subsection, after 3.3)

```latex
\subsection{Monotonicity of the predictions}
\label{subsec:results_monotonicity}

The deployed model had no violations of Eq.~\ref{eq:monotone}: across all nine target--feature pairs,
\lnum{mono_xgb_max_pct_violating}{0.0}\% of patients had a severity curve that moved against the required direction
(Table~\ref{tab:violations}). This is the guarantee of the ordinal construction, confirmed on the saved
models. None of the TabNet variants met the requirement. With the constraints of the previous version,
\lnum{mono_rev3_min_pct}{12.3}--\lnum{mono_rev3_max_pct}{91.8}\% of patients had a violation, depending on the
feature; with the per-target constraints of Table~\ref{tab:constraints},
\lnum{mono_tnpt_min_pct}{12.9}--\lnum{mono_tnpt_max_pct}{99.3}\%; and for the tuned TabNet, which kept the
transform for two targets only, \lnum{mono_tntuned_min_pct}{34.2}--\lnum{mono_tntuned_max_pct}{100.0}\%. The largest violations
reached \lnum{mono_tntuned_k_egfr_max}{1.02} on the 0--2 severity scale, about half its range. The isotonic transform
acts on the network's inputs and does not make its outputs monotone. This measured difference is the
reason the gradient-boosted model is deployed.

\begin{table}[!t]
\renewcommand{\arraystretch}{1.2}
\caption{Percentage of patients whose calibrated severity moves against the required direction anywhere
along the sweep of a constrained feature (largest violation on the 0--2 severity scale in brackets).
\lnum{mono_n_patients}{2,000} held-out test patients, 25-point sweep from the 1st to the 99th percentile,
all other features fixed. TabNet (previous): the revision~3 model, with one shared constraint vector;
(per-target): retrained with Table~\ref{tab:constraints}; (tuned): the tuned TabNet.}
\label{tab:violations}
\centering
\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{llcccc}
\toprule
\bfseries Target & \bfseries Feature & \bfseries \shortstack{Deployed\\XGBoost} &
\bfseries \shortstack{TabNet\\(previous)} & \bfseries \shortstack{TabNet\\(per-target)} &
\bfseries \shortstack{TabNet\\(tuned)} \\
\midrule
Sodium & SBP & \lnum{mono_xgb_max_pct_violating}{0.0} &
  \lnum{mono_rev3_na_sbp_pct}{23.6} (\lnum{mono_rev3_na_sbp_max}{0.39}) & \lnum{mono_tnpt_na_sbp_pct}{46.8} (\lnum{mono_tnpt_na_sbp_max}{0.45}) & \lnum{mono_tntuned_na_sbp_pct}{52.7} (\lnum{mono_tntuned_na_sbp_max}{0.42}) \\
 & DBP & \lnum{mono_xgb_max_pct_violating}{0.0} &
  \lnum{mono_rev3_na_dbp_pct}{77.4} (\lnum{mono_rev3_na_dbp_max}{0.18}) & \lnum{mono_tnpt_na_dbp_pct}{86.3} (\lnum{mono_tnpt_na_dbp_max}{0.36}) & \lnum{mono_tntuned_na_dbp_pct}{83.2} (\lnum{mono_tntuned_na_dbp_max}{0.22}) \\
Potassium & Serum K & \lnum{mono_xgb_max_pct_violating}{0.0} &
  \lnum{mono_rev3_k_serum_potassium_pct}{12.3} (\lnum{mono_rev3_k_serum_potassium_max}{0.25}) & \lnum{mono_tnpt_k_serum_potassium_pct}{43.2} (\lnum{mono_tnpt_k_serum_potassium_max}{0.25}) & \lnum{mono_tntuned_k_serum_potassium_pct}{34.2} (\lnum{mono_tntuned_k_serum_potassium_max}{0.48}) \\
 & Creatinine & \lnum{mono_xgb_max_pct_violating}{0.0} &
  \lnum{mono_rev3_k_creatinine_pct}{66.3} (\lnum{mono_rev3_k_creatinine_max}{0.46}) & \lnum{mono_tnpt_k_creatinine_pct}{60.4} (\lnum{mono_tnpt_k_creatinine_max}{0.57}) & \lnum{mono_tntuned_k_creatinine_pct}{81.4} (\lnum{mono_tntuned_k_creatinine_max}{0.59}) \\
 & eGFR & \lnum{mono_xgb_max_pct_violating}{0.0} &
  \lnum{mono_rev3_k_egfr_pct}{17.0} (\lnum{mono_rev3_k_egfr_max}{0.22}) & \lnum{mono_tnpt_k_egfr_pct}{12.9} (\lnum{mono_tnpt_k_egfr_max}{0.34}) & \lnum{mono_tntuned_k_egfr_pct}{88.4} (\lnum{mono_tntuned_k_egfr_max}{1.02}) \\
Protein & Creatinine & \lnum{mono_xgb_max_pct_violating}{0.0} &
  \lnum{mono_rev3_prot_creatinine_pct}{80.6} (\lnum{mono_rev3_prot_creatinine_max}{0.21}) & \lnum{mono_tnpt_prot_creatinine_pct}{62.9} (\lnum{mono_tnpt_prot_creatinine_max}{0.26}) & \lnum{mono_tntuned_prot_creatinine_pct}{100.0} (\lnum{mono_tntuned_prot_creatinine_max}{0.46}) \\
 & eGFR & \lnum{mono_xgb_max_pct_violating}{0.0} &
  \lnum{mono_rev3_prot_egfr_pct}{91.8} (\lnum{mono_rev3_prot_egfr_max}{0.43}) & \lnum{mono_tnpt_prot_egfr_pct}{99.3} (\lnum{mono_tnpt_prot_egfr_max}{0.46}) & \lnum{mono_tntuned_prot_egfr_pct}{85.7} (\lnum{mono_tntuned_prot_egfr_max}{0.64}) \\
Carbohydrate & HbA1c & \lnum{mono_xgb_max_pct_violating}{0.0} &
  \lnum{mono_rev3_carb_hba1c_pct}{13.6} (\lnum{mono_rev3_carb_hba1c_max}{0.50}) & \lnum{mono_tnpt_carb_hba1c_pct}{19.7} (\lnum{mono_tnpt_carb_hba1c_max}{0.42}) & \lnum{mono_tntuned_carb_hba1c_pct}{81.4} (\lnum{mono_tntuned_carb_hba1c_max}{0.69}) \\
 & FBS & \lnum{mono_xgb_max_pct_violating}{0.0} &
  \lnum{mono_rev3_carb_fbs_pct}{21.5} (\lnum{mono_rev3_carb_fbs_max}{0.53}) & \lnum{mono_tnpt_carb_fbs_pct}{21.5} (\lnum{mono_tnpt_carb_fbs_max}{0.58}) & \lnum{mono_tntuned_carb_fbs_pct}{99.9} (\lnum{mono_tntuned_carb_fbs_max}{0.78}) \\
\bottomrule
\end{tabular}
\end{table}
```

`[M: the "previous constraints" column is the revision 3 TabNet checked against the per-target
directions, which is what the reviewer asked about. Say so in the text if a reader could misread it.]`

---

## 4. Discussion and limitations

### 4.1 Discussion paragraph (replaces the TabNet-justification paragraph)
Replaces the Discussion text that argues for TabNet on attribution grounds; in revision 3 that argument
leaned on "the case for TabNet rests on ...". Where the paper is framed as a framework, the architecture
point goes here.

```latex
\textbf{The classifier is not the limiting factor.} Under an equal tuning budget, a gradient-boosted model
and TabNet reached macro-F1 within \lnum{cmp_carb_test_f1_diff}{0.005}--\lnum{cmp_na_test_f1_diff}{0.032} of each other, and
produced gram ceilings within $\pm25\%$ of each other for \lnum{td_ceil_model_vs_model_within25}{98.7}\% of
patient--ingredient pairs. The
portion engine consumes only a calibrated severity score, so any classifier that produces one, and that
meets the monotonicity requirement of Eq.~\ref{eq:monotone}, can be used without changing the rest of the
pipeline. That gradient boosting matches or exceeds a deep tabular model here is consistent with
benchmarks on medium-sized tabular data~\cite{grinsztajn2022tree,shwartzziv2022tabular}. What decided the
choice was not accuracy but a property of the output: a portion system should never allow more food as a
patient's measured risk rises, and only the ordinal gradient-boosted model guarantees that. The cost is
in the explanations. TreeSHAP attributions are less stable under input noise than TabNet's attention, and
about three times slower to compute, although they track the model's behaviour more closely on three of
four targets. Attributions describe the model and not physiology~\cite{lim_shap_2020}. For example, fasting
glucose ranks second for the protein proxy, which reflects associations in the cohort rather than a renal
mechanism.
```

### 4.2 Limitations (add to the limitations list)

```latex
\textbf{Model selection.} The hyperparameter search used a reduced budget (25 trials per target per
architecture, three inner folds) and a 3$\times$3 rather than 5$\times$5 final cross-validation, and each
architecture was tuned once, so variance between tuning runs is not captured. TabNet in particular may
benefit from a larger budget. For the protein proxy the deployed model trades high-risk detection for
macro-F1: TabNet's high-vs-rest AUROC and balanced accuracy were significantly higher. The selection
criteria were stated in this revision, after the comparison had been run.

\textbf{Monotonicity.} [CLINICIAN] The constraint directions are a modelling assumption grounded in the
cited guidelines and reviewed by the clinician co-author; they are not estimated from data, and a
monotone model is not thereby a correct one. The guarantee covers the severity score that sets the
portions, not the displayed risk tier. The empirical check sweeps one feature at a time over observed
ranges and so confirms, rather than proves, the guarantee, which follows from the construction.
```

`[CLINICIAN]` The phrase "reviewed by the clinician co-author" is true only after the sign-off. Until
then, write "pending review by the clinician co-author".

---

## 5. Response letter

`[M: paste the reviewer's verbatim comment above each response. Square-bracketed table names in the letter
(e.g. `Table~[violations]`) are placeholders for the final table numbers.]`

### 5.1 Response to Comment 1 (justification of the architecture)

```latex
\textbf{Response.} We thank the reviewer for this comment, which led to the largest change in this
revision. We agree that the previous version did not justify TabNet: it was tuned one setting at a time on
a single validation fold, and the gradient-boosting comparator was tuned even less. We have replaced both
with a systematic, equal-budget comparison and changed the deployed model as a result.

\emph{What was done.} Both architectures were tuned with Optuna (TPE sampler, fixed seed) under the same
budget of 25 trials per target, scored on the same three patient-grouped inner folds built from training
patients only; the held-out test set was not used for tuning. The best configuration of each was then
evaluated by 3$\times$3 repeated patient-grouped cross-validation (9 paired scores per target) and scored
once on the held-out test set. Differences were tested with the Nadeau--Bengio corrected resampled
$t$-test (cross-validation), DeLong's test (per-class AUROC) and a paired patient-level bootstrap
(macro-F1 and balanced accuracy), with Holm correction within each family and 95\% confidence intervals
for every difference (Methods, ``Outcome-risk models, tuning and calibration'').

\emph{Result.} XGBoost had equal or higher macro-F1 than TabNet on every target (Table~[architecture-comparison]). The
differences were small, \lnum{cmp_carb_test_f1_diff}{0.005}--\lnum{cmp_na_test_f1_diff}{0.032} on the test set. They were
significant after correction on both cross-validation and the test set for the sodium proxy, and on the test
set for potassium and protein. No target gave TabNet a significant macro-F1 advantage. For the protein
proxy, TabNet separated the high-risk class better (high-vs-rest AUROC \lnum{cmp_prot_test_auchigh_tabnet}{0.657} vs
\lnum{cmp_prot_test_auchigh_xgb}{0.611}) and had higher balanced accuracy; we report this as a trade-off and a
limitation. The two models produced practically the same portion ceilings (\lnum{td_ceil_tabnet_within25}{79.1}\% vs
\lnum{t9_xgboost_within25}{79.3}\% within $\pm25\%$ of the observed-outcome ceilings; difference not significant).

\emph{What changed in the paper.} Because accuracy did not favour TabNet, we no longer present it as the
basis of the system. The deployed model is now an ordinal gradient-boosted model (XGBoost), chosen on three
criteria that we now state explicitly: predictions monotone in every constrained feature, macro-F1 not
significantly below the alternative, and a per-patient attribution at inference. Only the ordinal XGBoost
met the first (see our response to Comment 2a). TabNet remains in the paper as the evaluated alternative,
with its measured advantages: more stable attributions, a smaller model and faster explanations. The
framework is presented as architecture-independent, and the title has been changed accordingly. Every
model-dependent result (Table~[deployed-vs-rules], ceiling agreement, parameter sensitivity, error
propagation, the use case and the recipe-level budgets) has been regenerated with the deployed model.
```

### 5.2 Response to Comment 2a (monotonic constraints)

```latex
\textbf{Response.} We agree, and thank the reviewer. In the previous version a single direction vector was
applied to all four targets, so features such as BMI and serum sodium were constrained for outcomes to
which they have no established monotone relation. In addition, for TabNet the constraint acted on the
inputs (an isotonic transform), which does not guarantee that the predictions are monotone; we had not
tested whether they were.

\emph{Per-target constraints.} Each target now has its own constraints (Table~[constraints]). A
feature is constrained only where its direction for the outcome that the target measures is established
in the cited guideline, and is otherwise unconstrained; the rationale and source for every cell, including
each zero, are in Supplementary Table~S4. [CLINICIAN] The table was reviewed by the clinician co-author.

\emph{Empirical check of the predictions.} We now test the requirement on the model's output directly. For
\lnum{mono_n_patients}{2,000} held-out test patients, each constrained feature is swept from its 1st to its 99th
percentile with all other features fixed, and we report the percentage of patients whose calibrated
severity moves against the required direction, and the largest such move (Table~[violations]).

\emph{Result.} The deployed ordinal XGBoost has no violations (\lnum{mono_xgb_max_pct_violating}{0.0}\% of patients for
every target and feature); its construction guarantees this, and the check confirms it on the released
models. Every TabNet variant violates the requirement: \lnum{mono_rev3_min_pct}{12.3}--\lnum{mono_rev3_max_pct}{91.8}\% of
patients for the previous model and \lnum{mono_tntuned_min_pct}{34.2}--\lnum{mono_tntuned_max_pct}{100.0}\% for the tuned TabNet.
We report these results rather than adding a post-hoc correction layer; they are the measured reason for
the change of deployed model described in our response to Comment 1. A regression test in the released
code fails if the deployed model's violation rate rises above zero.
```

---

## 6. New bibliography entries
Vancouver style, as in the existing list. Check each against the publisher's page before submission.

```latex
\bibitem{akiba2019optuna}
Akiba T, Sano S, Yanase T, Ohta T, Koyama M.
Optuna: A next-generation hyperparameter optimization framework.
In: Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining; 2019.
p. 2623--2631.
\url{https://doi.org/10.1145/3292500.3330701}

\bibitem{nadeau2003inference}
Nadeau C, Bengio Y.
Inference for the generalization error.
Machine Learning. 2003;52(3):239--281.
\url{https://doi.org/10.1023/A:1024068626366}

\bibitem{delong1988comparing}
DeLong ER, DeLong DM, Clarke-Pearson DL.
Comparing the areas under two or more correlated receiver operating characteristic curves: a nonparametric approach.
Biometrics. 1988;44(3):837--845.
\url{https://doi.org/10.2307/2531595}

\bibitem{holm1979simple}
Holm S.
A simple sequentially rejective multiple test procedure.
Scandinavian Journal of Statistics. 1979;6(2):65--70.

\bibitem{lundberg2020local}
Lundberg SM, Erion G, Chen H, DeGrave A, Prutkin JM, Nair B, et al.
From local explanations to global understanding with explainable AI for trees.
Nature Machine Intelligence. 2020;2(1):56--67.
\url{https://doi.org/10.1038/s42256-019-0138-9}

\bibitem{grinsztajn2022tree}
Grinsztajn L, Oyallon E, Varoquaux G.
Why do tree-based models still outperform deep learning on typical tabular data?
In: Advances in Neural Information Processing Systems 35 (NeurIPS 2022), Datasets and Benchmarks Track; 2022.

\bibitem{shwartzziv2022tabular}
Shwartz-Ziv R, Armon A.
Tabular data: Deep learning is not all you need.
Information Fusion. 2022;81:84--90.
\url{https://doi.org/10.1016/j.inffus.2021.11.011}
```

---

## 7. Other places in the manuscript that change with this
This file does not draft these. All of them are model-dependent, and the handover gives the new numbers.
- **"TabNet" appears 93 times and "deep learning" 12 times** in the revision 3 source. Each one needs a
  decision: deployed model, comparator, or delete.
- **Confusion-matrix figure** (caption "four TabNet ... classifiers"): regenerate from
  `artifacts/models/reports/evaluation/confusion_matrices.csv`.
- **`tab:ablations`** (data-augmentation ablations): TabNet-only. Either rerun them for the deployed
  model, or label them clearly as revision 3 TabNet results, or move them to the supplement.
- **`subsec:robustness`, `subsec:value` (`tab:strata`), deployment footprint, `subsec:tabnet_attribution`
  (`tab:attribution`):** rerun on the deployed model (handover §6.x). Attribution is now TreeSHAP, not
  attention.
- **Ceiling sensitivity (`tab:ceil_sens`), use case (`tab:usecase`), error propagation:** handover §5.
  The use-case tiers change on three of four targets.
- **Supplement:** S3 (search space and results), S4 (constraints with rationale, and violations) and the
  full comparison table come from `python clinical-models/export_r4_supplement.py`. The old TabNet tables
  `tab:tabnet-shared`, `tab:tuning` and `tab:monotonic` are replaced.

## 8. Numbers in the drafts that are not tagged
Each was checked against the artifact on 2026-12-29. None can be tagged as the checker stands.
- **Means across targets** (0.443, 0.349, 0.737): computed from the four per-target values in
  `evaluation/summary.json`. The checker has no mean aggregate.
- **Model − rules macro-F1 CIs** ([+0.041, +0.057], [+0.034, +0.043], [+0.087, +0.100],
  [+0.189, +0.202]): the column `diff_vs_rules_ci` in `evaluation/metrics_ci.csv` stores each interval as
  one text string.
- **DeLong counts** (7 higher, 1 lower, 4 no difference, out of 12): counted from
  `hpo/model_comparison_stats.json`.
- **Unchanged cohort figures** (238,418; 129,540–158,576; 74,663; 32,330; 59,205), model sizes
  (63.3 MB, 0.99 MB), xgboost 3.2.0 and the 0.001 rebuild difference: from the handover and the
  manifests.
- **`p_Holm < 0.001`** for the protein high-vs-rest AUROC: the ledger value rounds to 0.000.
