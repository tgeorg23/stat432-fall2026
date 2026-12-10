---
name: fit-grouped-svm
description: Fit, tune, evaluate, and audit binary SVM classifiers in Python with optional patient or entity grouping. Use for classification analyses requiring fold-specific preprocessing, common validation splits, continuous-score metrics, training-only threshold selection, and a protected final test set.
---
# Fit and Audit a Binary SVM
## 1 Define inputs and scope
Accept a data frame or path, target_column, positive_class, and an explicit feature_columns list. Also accept group_column optionally, exclude_columns, missing-value markers, numeric and categorical columns, approved transformations, prediction_time, eligibility rules, existing holdout and CV indices, kernel, C_grid, gamma_grid, scoring, threshold_rule, seed, output_directory, and stage.
Use defaults only when absent: kernel=rbf; C_grid=[0.1, 1, 10]; gamma_grid=[scale, 0.01, 0.1]; scoring=average_precision; threshold_rule=max_f1; seed=432; stage=development; five CV folds unless supplied folds override this; test fraction=0.20. Treat scale as a string. Record resolved settings. Require an explicit mapping when the source target has more than two categories; encode the specified positive label as 1 and specified negative labels as 0. Never silently map unexpected or missing labels to 0.
Identify the observation unit and prediction time. Exclude the outcome, IDs, grouping column, and post-outcome information from predictors. Report eligibility filters, missingness, class counts, and repeated observations per group. Reject missing group IDs without a defensible supplied rule. Request missing essential definitions before dependent work. Restrict this skill to binary classification.
## 2 Establish and audit common splits
Reuse supplied holdout and CV indices exactly. Check row identity, index bounds, nonoverlap, and class support. Otherwise use one fixed GroupShuffleSplit holdout when groups exist, or stratified train_test_split when they do not. Save stable row identifiers and partitions. Never search for a favorable random seed.
Use StratifiedGroupKFold within training data when groups exist; otherwise use shuffled StratifiedKFold. Precompute folds and reuse them across models. Keep fold indices relative to the training subset and verify their original-row mapping. Each training row must receive exactly one validation prediction. Assert zero row overlap and, when grouped, zero group overlap at both splitting levels. Require both classes in each fitting and validation subset. Document infeasible folds and reduce the common fold count if justified; never silently switch to row-wise validation.
Keep test data out of preprocessing, feature decisions, timing pilots, tuning, and threshold selection. Permit split-integrity and class-support checks, but do not use test performance or predictor distributions to guide development.
## 3 Fit preprocessing inside each fold
Build a ColumnTransformer within a Pipeline. Accept estimator_step as a configurable final-step name (default svm); use model when applying this skill to the published diabetes implementation. Prefix parameter keys with the actual step name. Process numeric inputs with training-fold median imputation, approved transformations, and StandardScaler. Process categorical inputs with a documented imputation rule and OneHotEncoder(handle_unknown=ignore). Use an explicit missing category by default; permit most-frequent imputation when prespecified, as in the published diabetes implementation. Treat coded categories as categorical. Handle sparse outputs consistently and never center an assembled sparse matrix. Flag all-missing features and invalid log transformations.
Fit every learned transformation, selector, and optional resampling step inside each fitting fold only. Do not preprocess all rows before splitting or all training rows before CV. Use SVC(kernel=rbf, probability=False), or LinearSVC for a linear fallback. Verify that decision_function increases toward class 1. Preserve validation and test prevalence. Select any class weights within CV and do not add automatic oversampling.
## 4 Check runtime and tune complexity
Time a few fits on subsets of training groups, retaining complete groups. Record rows, groups, parameters, runtime, and convergence. Treat timing as a feasibility check, not final performance. If RBF is impractical, document a linear fallback before final testing; use the common full training data for the final comparison.
Use GridSearchCV, or an equivalent explicit ParameterGrid loop that clones the entire pipeline for every fold and candidate, with the saved common folds. Search C and gamma jointly for RBF using the configured step prefix, such as svm__C and svm__gamma or model__C and model__gamma; search only C for LinearSVC. Select by mean CV AP unless another primary metric was prespecified. Compute AP and ROC AUC from decision scores, not hard predictions. Keep the primary metric consistent across classifiers.
Save all candidates, fold scores, means, variability, and fit times. Resolve ties deterministically using the first entry in the documented ordered grid. Report failed fits, convergence warnings, and boundary optima. Adjust the grid or optimization only from training evidence and rerun affected comparisons. Refit the selected pipeline on all training rows.
## 5 Select a threshold using development predictions
Clone the selected pipeline for each saved CV fold. Fit on that fold's training rows and predict decision scores for its validation rows. Save an out-of-fold table with row ID, group ID when applicable, true label, and score. Do not select thresholds using in-sample scores or test labels.
For max_f1, evaluate distinct finite out-of-fold score thresholds using score >= threshold for class 1. Maximize F1 and break ties with the smallest threshold, matching the first maximizing entry in the ascending thresholds returned by precision_recall_curve and selected by numpy.argmax. Record this tie convention before evaluation. Save the rule, threshold, precision, recall, and F1. Report an infeasible supplied threshold rule rather than silently changing it.
Label development estimates as potentially optimistic because hyperparameters were selected on the same development folds. Do not call this nested CV. Retain the independent test set for final assessment. Decision scores are not probabilities; their threshold need not equal 0.5.
## 6 Protect final evaluation
In audit stage, inspect supplied code, partitions, and saved outputs without rerunning final test predictions or changing the published model. Reconstruct split and class-support checks, verify fold-specific preprocessing, compare saved settings with the skill, and recompute threshold metrics from supplied confusion counts. A small training-only implementation check is permitted if clearly labeled. Distinguish directly verified evidence from missing logs and do not claim that this audit reproduces model fitting.
In development stage, return CV and out-of-fold results only. Save a locked configuration with features, target mapping, preprocessing, kernel, parameters, threshold, row and fold identities, seed, and software versions. Do not report final test metrics.
In final stage, require the locked configuration, verify matching data and partitions, refit on all training rows, and apply the frozen threshold to test scores. Report AP, ROC AUC, precision, recall, F1, test prevalence, a constant-score baseline, and a confusion matrix ordered [0, 1]. Record the evaluation. Never revise the model using test results or describe a reused test set as untouched. Disclose undefined metrics. If intervals are requested, resample whole patients or entities when grouped; otherwise resample independent observations.
## 7 Interpret and save evidence
Explain the selected kernel and parameters, validation design, baseline comparison, and threshold tradeoff. Compare other classifiers only when data, splits, and metrics match. Do not interpret nonlinear SVM parameters as variable effects. Optionally compute permutation importance on development validation data and state its limitations. Avoid causal or clinical-deployment claims.
Save runnable code, resolved settings, split and fold manifests, preprocessing details, CV results, out-of-fold predictions, threshold results, and warnings. In final stage, also save test predictions and metrics, a precision-recall curve, and a confusion matrix. Keep patient identifiers out of public report tables. State when code was generated but not executed; never invent performance or successful execution.
## 8 Audit and revise
Have a human inspect the code and evidence. Check patient separation at both levels, fold indexing, ID exclusion, fold-specific imputation and scaling, joint C and gamma search for RBF, score-based metrics, training-only threshold selection, and test-stage discipline. Verify output counts and files.
Record an actual revision using: observed issue; evidence; instruction changed; affected code or results; rerun outcome. If no error is found, make a justified clarity or reusability improvement and describe it honestly. Never present hypothetical bugs as observed findings. Preserve the revised full SKILL.md and explain what worked and what required correction in the report.
## 9 Configure the diabetes project
Use this example while retaining generic inputs for other datasets.
```yaml
target_column: readmitted_binary
positive_class: 1
group_column: patient_nbr
feature_columns:
  - time_in_hospital
  - num_lab_procedures
  - num_procedures
  - num_medications
  - number_diagnoses
  - number_outpatient
  - number_emergency
  - number_inpatient
  - age
exclude_columns: [encounter_id, patient_nbr, readmitted]
kernel: rbf
C_grid: [0.1, 1.0]
gamma_grid: [0.01, 0.1]
n_folds: 3
estimator_step: model
categorical_columns: [age]
categorical_imputation: most_frequent
scoring: average_precision
threshold_rule: max_f1
seed: 432
stage: development
```
After applying the agreed eligibility rules, verify source labels are <30, >30, or NO. Map <30 to 1 and the others to 0. Treat age as categorical; the other eight selected predictors are numeric. The published analysis uses raw counts without log1p transformation, three common grouped CV folds, and the grid above. These supplied project settings override generic defaults. Supply the exact project holdout and CV indices. Record any different transformations explicitly; do not retrospectively apply them to the published comparison. Use the audited SVM results in the common model comparison.
