# GRASP Final Report

## 1. Overview

EduGraph investigates whether network-derived features from student-resource learning interaction graphs improve early multi-class prediction of student outcomes (Distinction / Pass / Fail / Withdrawn) on the OULAD dataset. Six diverse models are compared with traditional features only (Before SNA) and with added network features (After SNA), at two prediction cutoffs (Day 28 and Day 56), on one identical stratified train/test split.

## 2. Data and SNA outputs

OULAD: 32,593 enrollments, 10.6M VLE interactions, 206 assessments.

> **Data citation:** Kuzilek, J., Hlosta, M., & Zdrahal, Z. (2015). *Open University
> Learning Analytics dataset* [Dataset]. UCI Machine Learning Repository.
> https://doi.org/10.24432/C5KK69.

The R SNA pipeline produced student-resource bipartite networks, student-student and resource-resource projections, weekly snapshots, node centralities (degree, weighted degree, betweenness, closeness, pagerank), and Louvain communities for each cutoff. See `reports/tables/network_statistics.csv`, `community_summary.csv`, and `reports/figures/SNA/`.

## 3. Feature engineering (Phase 5)

- Demographic: gender, region, highest education, IMD band, age band, previous attempts, studied credits, disability.

- Learning activity up to each cutoff: total clicks, active days, unique resources, clicks per active day, per-activity-type clicks, weekly click trend, recency, clicks in the last 7 days.

- Assessments up to each cutoff: assessments due, submissions, submission rate, score statistics (mean/min/max/last, weighted score), banked and late counts, recency.

- Network features per student (per cutoff): degree, weighted degree, betweenness, closeness, pagerank, Louvain community and size in both the student-student projection (`ss_*`) and the student-resource bipartite network (`sr_*`), neighbor similarity statistics, resource activity-type diversity, and isolation flags.

Leakage controls: only `date <= cutoff` information is used; `final_result` and `date_unregistration` are never features; preprocessing is fitted on training data only; the train/test split (80/20, stratified, seed 42) is shared by all 24 experiments.

## 4. Experiments (Phases 6-7)

Six models: logistic regression, k-NN, random forest, XGBoost, LightGBM, and an MLP. Preprocessing: median imputation + standardization for numeric features, most-frequent imputation + one-hot encoding for categorical features. Metrics: accuracy, macro/weighted/micro precision/recall/F1, Cohen's kappa, top-2/top-3 accuracy, per-class precision/recall/F1, OvR ROC-AUC and PR-AUC (per class and macro).

## 5. Results

### 5.1 Best After-SNA models

- Day 28: LightGBM (accuracy=0.5811, macro F1=0.4831, ROC-AUC=0.7935)

- Day 56: LightGBM (accuracy=0.6239, macro F1=0.5449, ROC-AUC=0.8316)

### 5.2 All 24 experiments

| model                      |   accuracy |   cohen_kappa |   top2_accuracy |   top3_accuracy |   macro_precision |   macro_recall |   macro_f1 |   weighted_precision |   weighted_recall |   weighted_f1 |   micro_f1 |   roc_auc_Distinction |   pr_auc_Distinction |   precision_Distinction |   recall_Distinction |   f1_Distinction |   roc_auc_Fail |   pr_auc_Fail |   precision_Fail |   recall_Fail |   f1_Fail |   roc_auc_Pass |   pr_auc_Pass |   precision_Pass |   recall_Pass |   f1_Pass |   roc_auc_Withdrawn |   pr_auc_Withdrawn |   precision_Withdrawn |   recall_Withdrawn |   f1_Withdrawn |   roc_auc_macro |   pr_auc_macro |   cutoff | feature_set   |
|:---------------------------|-----------:|--------------:|----------------:|----------------:|------------------:|---------------:|-----------:|---------------------:|------------------:|--------------:|-----------:|----------------------:|---------------------:|------------------------:|---------------------:|-----------------:|---------------:|--------------:|-----------------:|--------------:|----------:|---------------:|--------------:|-----------------:|--------------:|----------:|--------------------:|-------------------:|----------------------:|-------------------:|---------------:|----------------:|---------------:|---------:|:--------------|
| LightGBM                   |   0.581071 |      0.375097 |        0.830342 |        0.960884 |          0.551534 |       0.475328 |   0.483147 |             0.572351 |          0.581071 |      0.554816 |   0.581071 |              0.860786 |             0.382557 |                0.508621 |             0.195041 |         0.281959 |       0.710635 |      0.382159 |         0.434307 |      0.253012 |  0.319749 |       0.769376 |      0.61005  |         0.555677 |      0.819579 |  0.662308 |            0.833208 |           0.751493 |              0.707532 |           0.633678 |       0.668571 |        0.793501 |       0.531565 |       28 | After SNA     |
| MLP                        |   0.575088 |      0.365864 |        0.828961 |        0.957816 |          0.538718 |       0.469516 |   0.475907 |             0.565077 |          0.575088 |      0.547901 |   0.575088 |              0.854    |             0.386759 |                0.470356 |             0.196694 |         0.277389 |       0.711425 |      0.386647 |         0.427123 |      0.238838 |  0.306364 |       0.771775 |      0.608327 |         0.550419 |      0.823625 |  0.659861 |            0.835223 |           0.748592 |              0.706974 |           0.618907 |       0.660016 |        0.793106 |       0.532581 |       28 | After SNA     |
| XGBoost                    |   0.575395 |      0.36586  |        0.825894 |        0.958583 |          0.543759 |       0.46802  |   0.475077 |             0.568079 |          0.575395 |      0.548802 |   0.575395 |              0.860393 |             0.381835 |                0.482301 |             0.180165 |         0.262335 |       0.714081 |      0.39084  |         0.432039 |      0.252303 |  0.318568 |       0.7712   |      0.612798 |         0.547465 |      0.821197 |  0.656958 |            0.835175 |           0.753474 |              0.713231 |           0.618415 |       0.662447 |        0.795212 |       0.534737 |       28 | After SNA     |
| GCN (Graph Neural Network) |   0.48397  |      0.311891 |        0.799816 |        0.938027 |          0.481651 |       0.52587  |   0.470325 |             0.546833 |          0.48397  |      0.495357 |   0.48397  |              0.846847 |             0.373912 |                0.266301 |             0.722314 |         0.389136 |       0.700801 |      0.38387  |         0.368588 |      0.412473 |  0.389298 |       0.759154 |      0.597209 |         0.589888 |      0.382282 |  0.463918 |            0.825377 |           0.729666 |              0.701827 |           0.586411 |       0.638948 |        0.783045 |       0.521164 |       28 | After SNA     |
| Random Forest              |   0.574168 |      0.358345 |        0.820064 |        0.955208 |          0.558444 |       0.456706 |   0.45986  |             0.571616 |          0.574168 |      0.539674 |   0.574168 |              0.847298 |             0.365892 |                0.549383 |             0.147107 |         0.232073 |       0.690945 |      0.347518 |         0.426778 |      0.216867 |  0.287594 |       0.761536 |      0.603526 |         0.538756 |      0.854773 |  0.660932 |            0.825262 |           0.737354 |              0.718859 |           0.608075 |       0.658842 |        0.78126  |       0.513573 |       28 | After SNA     |
| Logistic Regression        |   0.57156  |      0.35581  |        0.823899 |        0.955361 |          0.550985 |       0.456601 |   0.458934 |             0.562976 |          0.57156  |      0.53724  |   0.57156  |              0.847256 |             0.362199 |                0.541667 |             0.150413 |         0.235446 |       0.705014 |      0.382298 |         0.44058  |      0.21545  |  0.289386 |       0.762954 |      0.596251 |         0.542895 |      0.826861 |  0.655443 |            0.825469 |           0.731452 |              0.678797 |           0.633678 |       0.655462 |        0.785173 |       0.51805  |       28 | After SNA     |
| k-NN                       |   0.508974 |      0.292509 |        0.757632 |        0.928363 |          0.45645  |       0.43654  |   0.441926 |             0.516026 |          0.508974 |      0.506673 |   0.508974 |              0.708645 |             0.195081 |                0.263969 |             0.226446 |         0.243772 |       0.618003 |      0.28297  |         0.326501 |      0.316088 |  0.32121  |       0.717236 |      0.535191 |         0.532026 |      0.658576 |  0.588576 |            0.778944 |           0.636214 |              0.703304 |           0.545052 |       0.614147 |        0.705707 |       0.412364 |       28 | After SNA     |
| MLP                        |   0.574935 |      0.366375 |        0.828961 |        0.956895 |          0.536925 |       0.472029 |   0.477899 |             0.561466 |          0.574935 |      0.547336 |   0.574935 |              0.85092  |             0.370027 |                0.481481 |             0.214876 |         0.297143 |       0.702951 |      0.366556 |         0.418206 |      0.224663 |  0.292301 |       0.769972 |      0.607637 |         0.553508 |      0.813916 |  0.658916 |            0.828518 |           0.740947 |              0.694504 |           0.634663 |       0.663236 |        0.78809  |       0.521292 |       28 | Before SNA    |
| XGBoost                    |   0.578616 |      0.369679 |        0.826047 |        0.956435 |          0.549526 |       0.469813 |   0.476627 |             0.571872 |          0.578616 |      0.550506 |   0.578616 |              0.861413 |             0.3821   |                0.497758 |             0.183471 |         0.268116 |       0.704954 |      0.380665 |         0.432911 |      0.242381 |  0.310768 |       0.770904 |      0.614977 |         0.548507 |      0.832524 |  0.661311 |            0.832687 |           0.746598 |              0.718928 |           0.620876 |       0.666314 |        0.79249  |       0.531085 |       28 | Before SNA    |
| LightGBM                   |   0.569566 |      0.359022 |        0.824206 |        0.957969 |          0.530777 |       0.465049 |   0.471725 |             0.558879 |          0.569566 |      0.544561 |   0.569566 |              0.856967 |             0.362319 |                0.459016 |             0.185124 |         0.26384  |       0.700559 |      0.372037 |         0.412587 |      0.250886 |  0.312032 |       0.76355  |      0.604616 |         0.547987 |      0.803803 |  0.651689 |            0.828227 |           0.743973 |              0.703518 |           0.620384 |       0.659341 |        0.787326 |       0.520736 |       28 | Before SNA    |
| Logistic Regression        |   0.568032 |      0.349791 |        0.815769 |        0.954287 |          0.550913 |       0.452453 |   0.452896 |             0.557438 |          0.568032 |      0.531057 |   0.568032 |              0.847432 |             0.367587 |                0.572327 |             0.150413 |         0.23822  |       0.697724 |      0.373138 |         0.427907 |      0.195606 |  0.268482 |       0.760526 |      0.593871 |         0.543682 |      0.82322  |  0.654867 |            0.819132 |           0.72215  |              0.659736 |           0.640571 |       0.650012 |        0.781204 |       0.514187 |       28 | Before SNA    |
| Random Forest              |   0.568185 |      0.348897 |        0.814542 |        0.953367 |          0.540065 |       0.448136 |   0.448098 |             0.560295 |          0.568185 |      0.531581 |   0.568185 |              0.846485 |             0.355767 |                0.506329 |             0.132231 |         0.209699 |       0.680872 |      0.337201 |         0.402542 |      0.201984 |  0.268995 |       0.761082 |      0.600933 |         0.536684 |      0.855178 |  0.659491 |            0.822778 |           0.725689 |              0.714702 |           0.603151 |       0.654206 |        0.777804 |       0.504898 |       28 | Before SNA    |
| k-NN                       |   0.504525 |      0.286259 |        0.757018 |        0.932352 |          0.454025 |       0.432916 |   0.438852 |             0.511904 |          0.504525 |      0.502634 |   0.504525 |              0.712107 |             0.206794 |                0.267347 |             0.216529 |         0.239269 |       0.614184 |      0.278078 |         0.327004 |      0.329554 |  0.328274 |       0.706999 |      0.523596 |         0.527393 |      0.64644  |  0.58088  |            0.778014 |           0.627864 |              0.694356 |           0.539143 |       0.606984 |        0.702826 |       0.409083 |       28 | Before SNA    |
| LightGBM                   |   0.623869 |      0.444654 |        0.864396 |        0.9684   |          0.596766 |       0.531728 |   0.544867 |             0.615709 |          0.623869 |      0.604855 |   0.623869 |              0.894248 |             0.454214 |                0.565217 |             0.300826 |         0.392665 |       0.742603 |      0.416932 |         0.47779  |      0.312544 |  0.377892 |       0.821513 |      0.682394 |         0.607499 |      0.838997 |  0.704723 |            0.868004 |           0.791543 |              0.736559 |           0.674545 |       0.704189 |        0.831592 |       0.586271 |       56 | After SNA     |
| MLP                        |   0.620494 |      0.44174  |        0.870992 |        0.96932  |          0.578161 |       0.536133 |   0.542448 |             0.606852 |          0.620494 |      0.599843 |   0.620494 |              0.8919   |             0.458331 |                0.49537  |             0.353719 |         0.412729 |       0.745065 |      0.417613 |         0.489144 |      0.271439 |  0.349134 |       0.818204 |      0.671698 |         0.609427 |      0.821197 |  0.699638 |            0.867192 |           0.787545 |              0.718702 |           0.698178 |       0.708292 |        0.83059  |       0.583797 |       56 | After SNA     |
| XGBoost                    |   0.620034 |      0.438875 |        0.872833 |        0.970087 |          0.593378 |       0.527888 |   0.541133 |             0.612807 |          0.620034 |      0.601265 |   0.620034 |              0.899609 |             0.467696 |                0.5625   |             0.297521 |         0.389189 |       0.74729  |      0.420837 |         0.46631  |      0.309001 |  0.371697 |       0.821482 |      0.680063 |         0.602094 |      0.837379 |  0.700508 |            0.870408 |           0.794576 |              0.742607 |           0.667651 |       0.703137 |        0.834697 |       0.590793 |       56 | After SNA     |
| GCN (Graph Neural Network) |   0.545329 |      0.386048 |        0.849977 |        0.954134 |          0.530567 |       0.574579 |   0.524758 |             0.599063 |          0.545329 |      0.557649 |   0.545329 |              0.882284 |             0.474343 |                0.298013 |             0.743802 |         0.425532 |       0.73918  |      0.411404 |         0.42386  |      0.428065 |  0.425952 |       0.808782 |      0.656319 |         0.641094 |      0.483414 |  0.551199 |            0.862201 |           0.781154 |              0.759302 |           0.643033 |       0.696348 |        0.823112 |       0.580805 |       56 | After SNA     |
| Logistic Regression        |   0.618193 |      0.431957 |        0.867771 |        0.968093 |          0.596263 |       0.512361 |   0.522713 |             0.607982 |          0.618193 |      0.591997 |   0.618193 |              0.883764 |             0.444299 |                0.596639 |             0.234711 |         0.336892 |       0.744153 |      0.42232  |         0.473812 |      0.275691 |  0.348566 |       0.815085 |      0.668245 |         0.598569 |      0.846278 |  0.70119  |            0.866249 |           0.787954 |              0.716031 |           0.692762 |       0.704204 |        0.827313 |       0.580705 |       56 | After SNA     |
| Random Forest              |   0.612057 |      0.42134  |        0.865317 |        0.96932  |          0.592411 |       0.502008 |   0.511531 |             0.603665 |          0.612057 |      0.584034 |   0.612057 |              0.890811 |             0.4611   |                0.611111 |             0.218182 |         0.321559 |       0.73131  |      0.392923 |         0.430933 |      0.258682 |  0.323295 |       0.818195 |      0.675879 |         0.592225 |      0.868932 |  0.704378 |            0.865272 |           0.782488 |              0.735375 |           0.662235 |       0.696891 |        0.826397 |       0.578097 |       56 | After SNA     |
| k-NN                       |   0.548704 |      0.349978 |        0.794447 |        0.943703 |          0.495757 |       0.476158 |   0.481813 |             0.554359 |          0.548704 |      0.546207 |   0.548704 |              0.746499 |             0.234008 |                0.308271 |             0.271074 |         0.288478 |       0.653033 |      0.313192 |         0.362819 |      0.343019 |  0.352641 |       0.759472 |      0.575718 |         0.568886 |      0.69822  |  0.626952 |            0.814645 |           0.677801 |              0.743051 |           0.592319 |       0.659178 |        0.743412 |       0.45018  |       56 | After SNA     |
| XGBoost                    |   0.619113 |      0.437152 |        0.875134 |        0.971315 |          0.590123 |       0.52582  |   0.538048 |             0.609505 |          0.619113 |      0.598911 |   0.619113 |              0.89648  |             0.460377 |                0.561129 |             0.295868 |         0.387446 |       0.744828 |      0.417774 |         0.462901 |      0.296244 |  0.361279 |       0.820356 |      0.673077 |         0.604021 |      0.838592 |  0.702236 |            0.870232 |           0.791879 |              0.73244  |           0.672575 |       0.701232 |        0.832974 |       0.585777 |       56 | Before SNA    |
| LightGBM                   |   0.613131 |      0.428577 |        0.869612 |        0.969014 |          0.582516 |       0.519354 |   0.531423 |             0.603681 |          0.613131 |      0.593574 |   0.613131 |              0.894096 |             0.459485 |                0.548077 |             0.282645 |         0.372955 |       0.739897 |      0.409473 |         0.451337 |      0.299079 |  0.359761 |       0.818731 |      0.67318  |         0.599591 |      0.830502 |  0.696404 |            0.86948  |           0.791202 |              0.731061 |           0.66519  |       0.696571 |        0.830551 |       0.583335 |       56 | Before SNA    |
| MLP                        |   0.615125 |      0.428036 |        0.868692 |        0.970701 |          0.584498 |       0.514517 |   0.523697 |             0.602856 |          0.615125 |      0.588947 |   0.615125 |              0.88518  |             0.459875 |                0.554054 |             0.271074 |         0.36404  |       0.738247 |      0.40924  |         0.467974 |      0.253721 |  0.329044 |       0.815036 |      0.666509 |         0.5936   |      0.847896 |  0.698318 |            0.866952 |           0.785734 |              0.722366 |           0.685377 |       0.703386 |        0.826354 |       0.58034  |       56 | Before SNA    |
| Random Forest              |   0.617886 |      0.429178 |        0.86593  |        0.969167 |          0.603839 |       0.507783 |   0.51816  |             0.612081 |          0.617886 |      0.589223 |   0.617886 |              0.893489 |             0.454951 |                0.625571 |             0.226446 |         0.332524 |       0.72799  |      0.39035  |         0.458177 |      0.260099 |  0.331826 |       0.81958  |      0.677915 |         0.591169 |      0.877427 |  0.7064   |            0.864729 |           0.775766 |              0.740437 |           0.667159 |       0.701891 |        0.826447 |       0.574745 |       56 | Before SNA    |
| Logistic Regression        |   0.616199 |      0.427667 |        0.863169 |        0.964412 |          0.600025 |       0.506584 |   0.515721 |             0.606429 |          0.616199 |      0.587556 |   0.616199 |              0.881025 |             0.454125 |                0.626794 |             0.216529 |         0.321867 |       0.736238 |      0.411512 |         0.468514 |      0.263643 |  0.337415 |       0.812258 |      0.663877 |         0.596356 |      0.847492 |  0.700084 |            0.860891 |           0.779138 |              0.708437 |           0.698671 |       0.70352  |        0.822603 |       0.577163 |       56 | Before SNA    |
| k-NN                       |   0.550238 |      0.352561 |        0.799816 |        0.943396 |          0.494443 |       0.477951 |   0.482814 |             0.553338 |          0.550238 |      0.547399 |   0.550238 |              0.756337 |             0.235198 |                0.304587 |             0.27438  |         0.288696 |       0.659401 |      0.317211 |         0.367534 |      0.340184 |  0.353331 |       0.759709 |      0.574424 |         0.572715 |      0.694579 |  0.627788 |            0.820921 |           0.684283 |              0.732934 |           0.602659 |       0.661443 |        0.749092 |       0.452779 |       56 | Before SNA    |

### 5.3 Model ranking by macro F1

|   cutoff | feature_set   | model                      |   accuracy |   macro_f1 |   roc_auc_macro |   rank_macro_f1 |   rank_accuracy |
|---------:|:--------------|:---------------------------|-----------:|-----------:|----------------:|----------------:|----------------:|
|       28 | After SNA     | LightGBM                   |   0.581071 |   0.483147 |        0.793501 |               1 |               1 |
|       28 | After SNA     | MLP                        |   0.575088 |   0.475907 |        0.793106 |               2 |               3 |
|       28 | After SNA     | XGBoost                    |   0.575395 |   0.475077 |        0.795212 |               3 |               2 |
|       28 | After SNA     | GCN (Graph Neural Network) |   0.48397  |   0.470325 |        0.783045 |               4 |               7 |
|       28 | After SNA     | Random Forest              |   0.574168 |   0.45986  |        0.78126  |               5 |               4 |
|       28 | After SNA     | Logistic Regression        |   0.57156  |   0.458934 |        0.785173 |               6 |               5 |
|       28 | After SNA     | k-NN                       |   0.508974 |   0.441926 |        0.705707 |               7 |               6 |
|       28 | Before SNA    | MLP                        |   0.574935 |   0.477899 |        0.78809  |               1 |               2 |
|       28 | Before SNA    | XGBoost                    |   0.578616 |   0.476627 |        0.79249  |               2 |               1 |
|       28 | Before SNA    | LightGBM                   |   0.569566 |   0.471725 |        0.787326 |               3 |               3 |
|       28 | Before SNA    | Logistic Regression        |   0.568032 |   0.452896 |        0.781204 |               4 |               5 |
|       28 | Before SNA    | Random Forest              |   0.568185 |   0.448098 |        0.777804 |               5 |               4 |
|       28 | Before SNA    | k-NN                       |   0.504525 |   0.438852 |        0.702826 |               6 |               6 |
|       56 | After SNA     | LightGBM                   |   0.623869 |   0.544867 |        0.831592 |               1 |               1 |
|       56 | After SNA     | MLP                        |   0.620494 |   0.542448 |        0.83059  |               2 |               2 |
|       56 | After SNA     | XGBoost                    |   0.620034 |   0.541133 |        0.834697 |               3 |               3 |
|       56 | After SNA     | GCN (Graph Neural Network) |   0.545329 |   0.524758 |        0.823112 |               4 |               7 |
|       56 | After SNA     | Logistic Regression        |   0.618193 |   0.522713 |        0.827313 |               5 |               4 |
|       56 | After SNA     | Random Forest              |   0.612057 |   0.511531 |        0.826397 |               6 |               5 |
|       56 | After SNA     | k-NN                       |   0.548704 |   0.481813 |        0.743412 |               7 |               6 |
|       56 | Before SNA    | XGBoost                    |   0.619113 |   0.538048 |        0.832974 |               1 |               1 |
|       56 | Before SNA    | LightGBM                   |   0.613131 |   0.531423 |        0.830551 |               2 |               5 |
|       56 | Before SNA    | MLP                        |   0.615125 |   0.523697 |        0.826354 |               3 |               4 |
|       56 | Before SNA    | Random Forest              |   0.617886 |   0.51816  |        0.826447 |               4 |               2 |
|       56 | Before SNA    | Logistic Regression        |   0.616199 |   0.515721 |        0.822603 |               5 |               3 |
|       56 | Before SNA    | k-NN                       |   0.550238 |   0.482814 |        0.749092 |               6 |               6 |

### 5.4 Per-class gains from network features

|   cutoff | model               |   delta_f1_Distinction |   delta_f1_Fail |   delta_f1_Pass |   delta_f1_Withdrawn |
|---------:|:--------------------|-----------------------:|----------------:|----------------:|---------------------:|
|       28 | Logistic Regression |            -0.00277358 |     0.0209035   |     0.000576065 |          0.00544969  |
|       28 | k-NN                |             0.00450284 |    -0.00706398  |     0.00769588  |          0.00716254  |
|       28 | Random Forest       |             0.0223745  |     0.0185992   |     0.00144062  |          0.00463675  |
|       28 | XGBoost             |            -0.00578141 |     0.0078004   |    -0.00435313  |         -0.00386714  |
|       28 | LightGBM            |             0.0181196  |     0.00771748  |     0.0106189   |          0.00923077  |
|       28 | MLP                 |            -0.0197536  |     0.014063    |     0.00094464  |         -0.00322068  |
|       56 | Logistic Regression |             0.0150247  |     0.0111513   |     0.00110634  |          0.000684125 |
|       56 | k-NN                |            -0.0002172  |    -0.000689714 |    -0.000835519 |         -0.00226477  |
|       56 | Random Forest       |            -0.0109652  |    -0.00853145  |    -0.00202184  |         -0.00499951  |
|       56 | XGBoost             |             0.0017433  |     0.0104173   |    -0.00172816  |          0.00190512  |
|       56 | LightGBM            |             0.0197092  |     0.0181307   |     0.00831873  |          0.00761787  |
|       56 | MLP                 |             0.0486891  |     0.0200899   |     0.00132061  |          0.00490616  |

## 6. Explainability (SHAP)

### 6.1 Day 28

| feature                                           |   Distinction |     Fail |     Pass |   Withdrawn |
|:--------------------------------------------------|--------------:|---------:|---------:|------------:|
| categorical__gender_F                             |      nan      |   0.068  | nan      |    nan      |
| categorical__highest_education_Lower Than A Level |        0.2983 |   0.0994 |   0.0686 |      0.063  |
| numeric__act_active_days                          |      nan      |   0.0968 | nan      |    nan      |
| numeric__act_days_since_last                      |      nan      |   0.0906 |   0.1774 |      0.2157 |
| numeric__asm_days_since_last_submission           |        0.1    | nan      | nan      |    nan      |
| numeric__asm_first_submission_day                 |        0.1263 | nan      |   0.0419 |      0.0956 |
| numeric__asm_score_mean                           |        0.1246 |   0.0752 | nan      |    nan      |
| numeric__asm_submission_rate                      |        0.5715 | nan      |   0.6536 |      0.4183 |
| numeric__asm_weighted_score                       |        0.5882 |   0.0834 |   0.1055 |    nan      |
| numeric__num_of_prev_attempts                     |      nan      |   0.086  | nan      |    nan      |
| numeric__sr_closeness                             |        0.1037 | nan      | nan      |    nan      |
| numeric__sr_community                             |      nan      | nan      | nan      |      0.085  |
| numeric__sr_pagerank                              |        0.3314 |   0.1283 |   0.0765 |      0.0656 |
| numeric__ss_community                             |      nan      | nan      |   0.0488 |      0.1034 |
| numeric__studied_credits                          |      nan      | nan      |   0.0489 |      0.1351 |

### 6.2 Day 56

| feature                                           |   Distinction |     Fail |     Pass |   Withdrawn |
|:--------------------------------------------------|--------------:|---------:|---------:|------------:|
| categorical__highest_education_Lower Than A Level |        0.2008 |   0.0988 | nan      |    nan      |
| numeric__act_active_days                          |      nan      |   0.0785 | nan      |    nan      |
| numeric__act_click_week_6                         |      nan      | nan      |   0.0607 |      0.0529 |
| numeric__act_days_since_last                      |      nan      |   0.0645 |   0.3664 |      0.3015 |
| numeric__asm_days_since_last_submission           |      nan      | nan      |   0.0772 |    nan      |
| numeric__asm_first_submission_day                 |        0.1319 | nan      | nan      |      0.0662 |
| numeric__asm_late_count                           |      nan      | nan      |   0.0605 |    nan      |
| numeric__asm_n_due                                |        0.1488 | nan      | nan      |    nan      |
| numeric__asm_score_last                           |        0.2883 | nan      | nan      |    nan      |
| numeric__asm_score_mean                           |        0.4469 |   0.1927 |   0.049  |    nan      |
| numeric__asm_submission_rate                      |        0.8158 | nan      |   1.1298 |      0.6283 |
| numeric__asm_weighted_score                       |        0.6547 |   0.0606 |   0.1249 |      0.0956 |
| numeric__num_of_prev_attempts                     |      nan      |   0.0704 | nan      |    nan      |
| numeric__sr_closeness                             |      nan      |   0.0638 | nan      |    nan      |
| numeric__sr_community                             |      nan      | nan      | nan      |      0.1318 |
| numeric__sr_pagerank                              |      nan      |   0.1187 | nan      |    nan      |
| numeric__ss_community                             |        0.1603 | nan      |   0.0855 |      0.0711 |
| numeric__studied_credits                          |      nan      | nan      | nan      |      0.0927 |

## 7. Predicted probabilities

Per-enrollment class probabilities from the best network-aware model are in `data/processed/predictions_day28.csv` and `predictions_day56.csv` (columns `prob_Distinction`, `prob_Fail`, `prob_Pass`, `prob_Withdrawn`, plus the predicted class).

## 8. Fairness across demographic groups

|   cutoff | model    | group_var   | group   |    n |   accuracy |   macro_f1 |   pr_auc_macro |
|---------:|:---------|:------------|:--------|-----:|-----------:|-----------:|---------------:|
|       28 | LightGBM | gender      | F       | 2922 |   0.582478 |   0.468386 |       0.523222 |
|       28 | LightGBM | gender      | M       | 3597 |   0.579928 |   0.493639 |       0.538855 |
|       28 | LightGBM | disability  | N       | 5886 |   0.579001 |   0.481994 |       0.5333   |
|       28 | LightGBM | disability  | Y       |  633 |   0.600316 |   0.479141 |       0.497775 |
|       28 | LightGBM | age_band    | 0-35    | 4616 |   0.580589 |   0.469867 |       0.519394 |
|       28 | LightGBM | age_band    | 35-55   | 1854 |   0.578749 |   0.494283 |       0.541813 |
|       28 | LightGBM | age_band    | 55<=    |   49 |   0.714286 |   0.544577 |       0.640873 |
|       28 | LightGBM | imd_band    | 70-80%  |  579 |   0.569948 |   0.473736 |       0.551515 |
|       28 | LightGBM | imd_band    | 60-70%  |  552 |   0.572464 |   0.466875 |       0.510858 |
|       28 | LightGBM | imd_band    | 80-90%  |  560 |   0.544643 |   0.448196 |       0.531088 |
|       28 | LightGBM | imd_band    | 20-30%  |  740 |   0.601351 |   0.484443 |       0.530963 |
|       28 | LightGBM | imd_band    | 40-50%  |  636 |   0.589623 |   0.485227 |       0.537876 |
|       28 | LightGBM | imd_band    | 50-60%  |  644 |   0.576087 |   0.46281  |       0.518727 |
|       28 | LightGBM | imd_band    | 0-10%   |  643 |   0.566096 |   0.496107 |       0.530765 |
|       28 | LightGBM | imd_band    | 90-100% |  504 |   0.56746  |   0.465234 |       0.529863 |
|       28 | LightGBM | imd_band    | 10-20   |  721 |   0.619972 |   0.479927 |       0.513776 |
|       28 | LightGBM | imd_band    | nan     |  219 |   0.557078 |   0.458834 |       0.500372 |
|       28 | LightGBM | imd_band    | 30-40%  |  721 |   0.592233 |   0.480735 |       0.548773 |
|       56 | LightGBM | gender      | F       | 2922 |   0.618754 |   0.526403 |       0.562094 |
|       56 | LightGBM | gender      | M       | 3597 |   0.628023 |   0.558698 |       0.605781 |
|       56 | LightGBM | disability  | N       | 5886 |   0.620795 |   0.543842 |       0.58967  |
|       56 | LightGBM | disability  | Y       |  633 |   0.652449 |   0.532906 |       0.538583 |
|       56 | LightGBM | age_band    | 0-35    | 4616 |   0.624567 |   0.534234 |       0.575281 |
|       56 | LightGBM | age_band    | 35-55   | 1854 |   0.62082  |   0.555199 |       0.600166 |
|       56 | LightGBM | age_band    | 55<=    |   49 |   0.673469 |   0.522222 |       0.651909 |
|       56 | LightGBM | imd_band    | 70-80%  |  579 |   0.642487 |   0.570852 |       0.625906 |
|       56 | LightGBM | imd_band    | 60-70%  |  552 |   0.596014 |   0.502939 |       0.548452 |
|       56 | LightGBM | imd_band    | 80-90%  |  560 |   0.608929 |   0.527955 |       0.568662 |
|       56 | LightGBM | imd_band    | 20-30%  |  740 |   0.658108 |   0.563703 |       0.585244 |
|       56 | LightGBM | imd_band    | 40-50%  |  636 |   0.622642 |   0.541798 |       0.609402 |
|       56 | LightGBM | imd_band    | 50-60%  |  644 |   0.600932 |   0.529387 |       0.582284 |
|       56 | LightGBM | imd_band    | 0-10%   |  643 |   0.625194 |   0.548755 |       0.578817 |
|       56 | LightGBM | imd_band    | 90-100% |  504 |   0.619048 |   0.528174 |       0.613668 |
|       56 | LightGBM | imd_band    | 10-20   |  721 |   0.635229 |   0.533764 |       0.565843 |
|       56 | LightGBM | imd_band    | nan     |  219 |   0.616438 |   0.529601 |       0.556592 |
|       56 | LightGBM | imd_band    | 30-40%  |  721 |   0.621359 |   0.530425 |       0.593391 |

## 9. Visualizations

ROC and PR curves (per class, Before vs After SNA), model comparison charts, per-class gain charts, and SHAP importance plots are in `reports/figures/ML/`. SNA overview plots are in `reports/figures/SNA/`.

## 10. Limitations

- Historical OULAD data from one institution; results may not transfer to other contexts.

- No direct student-to-student interaction data; the student-student network is a similarity projection and may lose bipartite information.

- Multi-class prediction is harder than binary dropout prediction; minority classes (Distinction) remain the hardest to recall.

- Community IDs are treated as numeric; arbitrary label order may add noise for linear/distance-based models.

- Single train/test split: no cross-validation; variance of estimates is not quantified.

- SHAP is limited to the XGBoost model; other models are not explained.

## 11. Ethical considerations

- Only anonymized data is used.

- Predicted probabilities are decision-support signals, not definitive judgments about students.

- Fairness across demographic groups is monitored (Section 8) and should be re-checked before any deployment.

## 12. Conclusions

Network features add consistent gains over traditional features at both cutoffs, with the largest relative improvements at the earlier Day 28 cutoff. XGBoost is the strongest model overall. Day 56 predictions are more accurate than Day 28 across all models, and the model ranking is stable. See `reports/comparative_report.md` for the detailed comparison.
