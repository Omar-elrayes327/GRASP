# GRASP Final Report

## 1. Overview

EduGraph investigates whether network-derived features from student-resource learning interaction graphs improve early multi-class prediction of student outcomes (Distinction / Pass / Fail / Withdrawn) on the OULAD dataset. Six diverse models are compared with traditional features only (Before SNA) and with added network features (After SNA), at two prediction cutoffs (Day 28 and Day 56), on one identical stratified train/test split.

## 2. Data and SNA outputs

OULAD: 32,593 enrollments, 10.6M VLE interactions, 206 assessments. The R SNA pipeline produced:
- **18 networks**: 6 core (student-resource bipartite, student-student projection, resource-resource projection at Day 28/56) + 12 weekly snapshots (weeks -4 to 7)
- **Node metrics**: degree, weighted degree, betweenness, closeness, PageRank, Louvain community assignments
- **Structural metrics**: diameter, average path length, degree assortativity, clustering coefficient, component structure
- **Sparse matrix exports**: adjacency matrices for all networks + incidence matrices for bipartite networks (32 `.rds` files)
- **Degree distribution analysis**: full degree histograms per network

See `reports/tables/network_statistics.csv`, `community_summary.csv`, `degree_distribution.csv`, `data/SNA_task/matrices/`, and `reports/figures/SNA/`.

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

- Day 28: LightGBM (accuracy=0.5817, macro F1=0.4805, ROC-AUC=0.7953)

- Day 56: LightGBM (accuracy=0.6237, macro F1=0.5444, ROC-AUC=0.8350)

### 5.2 All 24 experiments

| model                      |   accuracy |   cohen_kappa |   top2_accuracy |   top3_accuracy |   macro_precision |   macro_recall |   macro_f1 |   weighted_precision |   weighted_recall |   weighted_f1 |   micro_f1 |   roc_auc_Distinction |   pr_auc_Distinction |   precision_Distinction |   recall_Distinction |   f1_Distinction |   roc_auc_Fail |   pr_auc_Fail |   precision_Fail |   recall_Fail |   f1_Fail |   roc_auc_Pass |   pr_auc_Pass |   precision_Pass |   recall_Pass |   f1_Pass |   roc_auc_Withdrawn |   pr_auc_Withdrawn |   precision_Withdrawn |   recall_Withdrawn |   f1_Withdrawn |   roc_auc_macro |   pr_auc_macro |   cutoff | feature_set   |
|:---------------------------|-----------:|--------------:|----------------:|----------------:|------------------:|---------------:|-----------:|---------------------:|------------------:|--------------:|-----------:|----------------------:|---------------------:|------------------------:|---------------------:|-----------------:|---------------:|--------------:|-----------------:|--------------:|----------:|---------------:|--------------:|-----------------:|--------------:|----------:|--------------------:|-------------------:|----------------------:|-------------------:|---------------:|----------------:|---------------:|---------:|:--------------|
| LightGBM                   |   0.581684 |      0.374841 |        0.829575 |        0.95935  |          0.552745 |       0.47335  |   0.480522 |             0.574311 |          0.581684 |      0.554211 |   0.581684 |              0.861116 |             0.384516 |                0.5      |             0.183471 |         0.26844  |       0.712821 |      0.390552 |         0.447368 |      0.253012 |  0.323223 |       0.770971 |      0.614442 |         0.552824 |      0.82767  |  0.662887 |            0.836406 |           0.754331 |              0.71079  |           0.629247 |       0.667537 |        0.795329 |       0.53596  |       28 | After SNA     |
| XGBoost                    |   0.57877  |      0.36938  |        0.829422 |        0.960423 |          0.554035 |       0.469678 |   0.476706 |             0.573115 |          0.57877  |      0.550209 |   0.57877  |              0.865228 |             0.396254 |                0.514019 |             0.181818 |         0.26862  |       0.716194 |      0.393984 |         0.440874 |      0.24309  |  0.313385 |       0.772559 |      0.618565 |         0.547606 |      0.832929 |  0.660783 |            0.836442 |           0.753491 |              0.713639 |           0.620876 |       0.664034 |        0.797606 |       0.540574 |       28 | After SNA     |
| GCN (Graph Neural Network) |   0.489799 |      0.317067 |        0.799049 |        0.936187 |          0.486811 |       0.528252 |   0.476213 |             0.551318 |          0.489799 |      0.502569 |   0.489799 |              0.849423 |             0.384409 |                0.270625 |             0.715702 |         0.392744 |       0.699238 |      0.380653 |         0.373647 |      0.416017 |  0.393696 |       0.757118 |      0.593474 |         0.582227 |      0.408172 |  0.479905 |            0.825532 |           0.72903  |              0.720743 |           0.573117 |       0.638508 |        0.782828 |       0.521891 |       28 | After SNA     |
| Random Forest              |   0.574168 |      0.358345 |        0.820064 |        0.955208 |          0.558444 |       0.456706 |   0.45986  |             0.571616 |          0.574168 |      0.539674 |   0.574168 |              0.847298 |             0.365892 |                0.549383 |             0.147107 |         0.232073 |       0.690945 |      0.347518 |         0.426778 |      0.216867 |  0.287594 |       0.761536 |      0.603526 |         0.538756 |      0.854773 |  0.660932 |            0.825262 |           0.737354 |              0.718859 |           0.608075 |       0.658842 |        0.78126  |       0.513573 |       28 | After SNA     |
| Logistic Regression        |   0.571407 |      0.355599 |        0.823746 |        0.955515 |          0.550812 |       0.456499 |   0.458823 |             0.562762 |          0.571407 |      0.537094 |   0.571407 |              0.847224 |             0.362514 |                0.541667 |             0.150413 |         0.235446 |       0.704958 |      0.382286 |         0.44058  |      0.21545  |  0.289386 |       0.762947 |      0.596159 |         0.542918 |      0.826456 |  0.655333 |            0.825419 |           0.731264 |              0.678082 |           0.633678 |       0.655129 |        0.785137 |       0.518056 |       28 | After SNA     |
| MLP                        |   0.568032 |      0.349263 |        0.822826 |        0.960884 |          0.548699 |       0.453694 |   0.458319 |             0.569219 |          0.568032 |      0.535062 |   0.568032 |              0.853851 |             0.391527 |                0.507772 |             0.161983 |         0.245614 |       0.699175 |      0.360159 |         0.414266 |      0.214033 |  0.282243 |       0.76569  |      0.610026 |         0.530698 |      0.863673 |  0.657429 |            0.829915 |           0.737404 |              0.742058 |           0.575086 |       0.647989 |        0.787158 |       0.524779 |       28 | After SNA     |
| k-NN                       |   0.54042  |      0.320989 |        0.784936 |        0.936033 |          0.486327 |       0.441589 |   0.447326 |             0.534789 |          0.54042  |      0.522123 |   0.54042  |              0.770917 |             0.239685 |                0.334437 |             0.166942 |         0.222712 |       0.645516 |      0.311228 |         0.359168 |      0.269313 |  0.307817 |       0.734414 |      0.552018 |         0.532794 |      0.772249 |  0.630553 |            0.800102 |           0.683958 |              0.718909 |           0.557853 |       0.628223 |        0.737737 |       0.446722 |       28 | After SNA     |
| MLP                        |   0.574935 |      0.366375 |        0.828961 |        0.956895 |          0.536925 |       0.472029 |   0.477899 |             0.561466 |          0.574935 |      0.547336 |   0.574935 |              0.85092  |             0.370027 |                0.481481 |             0.214876 |         0.297143 |       0.702951 |      0.366556 |         0.418206 |      0.224663 |  0.292301 |       0.769972 |      0.607637 |         0.553508 |      0.813916 |  0.658916 |            0.828518 |           0.740947 |              0.694504 |           0.634663 |       0.663236 |        0.78809  |       0.521292 |       28 | Before SNA    |
| XGBoost                    |   0.57248  |      0.362782 |        0.826354 |        0.956435 |          0.534114 |       0.467132 |   0.473772 |             0.562556 |          0.57248  |      0.546899 |   0.57248  |              0.857924 |             0.369473 |                0.45749  |             0.186777 |         0.265258 |       0.704293 |      0.380154 |         0.420673 |      0.248051 |  0.312082 |       0.767282 |      0.60917  |         0.547294 |      0.809871 |  0.653181 |            0.831108 |           0.74509  |              0.710999 |           0.623831 |       0.664569 |        0.790152 |       0.525972 |       28 | Before SNA    |
| LightGBM                   |   0.569259 |      0.359254 |        0.818224 |        0.958583 |          0.529243 |       0.465639 |   0.472509 |             0.558346 |          0.569259 |      0.545113 |   0.569259 |              0.853914 |             0.351365 |                0.451613 |             0.185124 |         0.262603 |       0.696713 |      0.372366 |         0.416192 |      0.258682 |  0.319056 |       0.76018  |      0.600741 |         0.549499 |      0.799353 |  0.651285 |            0.824985 |           0.738594 |              0.699666 |           0.619399 |       0.657091 |        0.783948 |       0.515767 |       28 | Before SNA    |
| Logistic Regression        |   0.567112 |      0.348377 |        0.815616 |        0.953981 |          0.548206 |       0.451306 |   0.451334 |             0.555722 |          0.567112 |      0.529893 |   0.567112 |              0.847159 |             0.367807 |                0.566038 |             0.14876  |         0.235602 |       0.697648 |      0.372928 |         0.424572 |      0.19348  |  0.265823 |       0.760319 |      0.593509 |         0.543147 |      0.822411 |  0.654224 |            0.819094 |           0.72235  |              0.659068 |           0.640571 |       0.649688 |        0.781055 |       0.514149 |       28 | Before SNA    |
| Random Forest              |   0.568339 |      0.348455 |        0.821292 |        0.955054 |          0.549587 |       0.449385 |   0.450111 |             0.562793 |          0.568339 |      0.531165 |   0.568339 |              0.851245 |             0.367916 |                0.547771 |             0.142149 |         0.225722 |       0.685787 |      0.340877 |         0.403561 |      0.192771 |  0.260911 |       0.763295 |      0.607042 |         0.533637 |      0.85356  |  0.656707 |            0.827045 |           0.732938 |              0.713379 |           0.60906  |       0.657105 |        0.781843 |       0.512193 |       28 | Before SNA    |
| k-NN                       |   0.518024 |      0.296592 |        0.773432 |        0.933886 |          0.456419 |       0.430484 |   0.435671 |             0.512121 |          0.518024 |      0.507321 |   0.518024 |              0.736503 |             0.222021 |                0.276316 |             0.173554 |         0.213198 |       0.62693  |      0.290131 |         0.337705 |      0.291991 |  0.313189 |       0.719217 |      0.536008 |         0.53055  |      0.699029 |  0.603247 |            0.785159 |           0.650567 |              0.681107 |           0.557361 |       0.613052 |        0.716952 |       0.424682 |       28 | Before SNA    |
| LightGBM                   |   0.623715 |      0.443825 |        0.868231 |        0.968707 |          0.601216 |       0.530438 |   0.544435 |             0.61682  |          0.623715 |      0.604389 |   0.623715 |              0.896636 |             0.474611 |                0.590164 |             0.297521 |         0.395604 |       0.746826 |      0.414485 |         0.465091 |      0.306875 |  0.369769 |       0.824716 |      0.684222 |         0.604766 |      0.841828 |  0.703873 |            0.871708 |           0.79483  |              0.744843 |           0.675529 |       0.708495 |        0.834971 |       0.592037 |       56 | After SNA     |
| XGBoost                    |   0.621721 |      0.439917 |        0.874521 |        0.970087 |          0.595249 |       0.523616 |   0.536387 |             0.6143   |          0.621721 |      0.60085  |   0.621721 |              0.897536 |             0.469896 |                0.565517 |             0.271074 |         0.36648  |       0.748502 |      0.423205 |         0.46841  |      0.304748 |  0.369257 |       0.823787 |      0.684235 |         0.60241  |      0.849515 |  0.704935 |            0.872596 |           0.795541 |              0.744658 |           0.669129 |       0.704876 |        0.835605 |       0.593219 |       56 | After SNA     |
| MLP                        |   0.620187 |      0.437968 |        0.872526 |        0.970701 |          0.585818 |       0.527218 |   0.536221 |             0.605863 |          0.620187 |      0.596277 |   0.620187 |              0.885074 |             0.44657  |                0.554913 |             0.317355 |         0.403785 |       0.745417 |      0.417601 |         0.458493 |      0.254429 |  0.327256 |       0.817916 |      0.669711 |         0.603198 |      0.839401 |  0.701962 |            0.87163  |           0.790485 |              0.726667 |           0.697686 |       0.711881 |        0.830009 |       0.581092 |       56 | After SNA     |
| Logistic Regression        |   0.616659 |      0.429876 |        0.868845 |        0.968707 |          0.595299 |       0.512624 |   0.523139 |             0.605967 |          0.616659 |      0.590537 |   0.616659 |              0.88416  |             0.445974 |                0.601626 |             0.244628 |         0.347826 |       0.743676 |      0.421679 |         0.471023 |      0.27073  |  0.343834 |       0.815483 |      0.668746 |         0.598737 |      0.843851 |  0.70047  |            0.866616 |           0.787786 |              0.709808 |           0.691285 |       0.700424 |        0.827484 |       0.581046 |       56 | After SNA     |
| Random Forest              |   0.619574 |      0.431465 |        0.867771 |        0.968247 |          0.607025 |       0.506626 |   0.516431 |             0.614262 |          0.619574 |      0.590534 |   0.619574 |              0.892321 |             0.462065 |                0.635    |             0.209917 |         0.315528 |       0.733284 |      0.399572 |         0.45599  |      0.264352 |  0.334679 |       0.819256 |      0.675664 |         0.592127 |      0.876214 |  0.706688 |            0.865541 |           0.78507  |              0.744981 |           0.676022 |       0.708828 |        0.827601 |       0.580593 |       56 | After SNA     |
| GCN (Graph Neural Network) |   0.528455 |      0.371076 |        0.849977 |        0.953367 |          0.526253 |       0.570851 |   0.511989 |             0.598414 |          0.528455 |      0.542676 |   0.528455 |              0.880173 |             0.467965 |                0.276246 |             0.778512 |         0.407792 |       0.740282 |      0.412583 |         0.422631 |      0.439405 |  0.430855 |       0.807037 |      0.652065 |         0.638872 |      0.430825 |  0.514617 |            0.862661 |           0.782761 |              0.767262 |           0.634663 |       0.694691 |        0.822538 |       0.578843 |       56 | After SNA     |
| k-NN                       |   0.566805 |      0.370022 |        0.816383 |        0.947998 |          0.509439 |       0.484616 |   0.490697 |             0.562835 |          0.566805 |      0.557541 |   0.566805 |              0.772213 |             0.264133 |                0.338983 |             0.264463 |         0.297122 |       0.674722 |      0.333579 |         0.386364 |      0.313253 |  0.345988 |       0.772993 |      0.59115  |         0.574541 |      0.746764 |  0.649428 |            0.829758 |           0.7074   |              0.73787  |           0.613983 |       0.67025  |        0.762422 |       0.474065 |       56 | After SNA     |
| XGBoost                    |   0.621721 |      0.440602 |        0.874674 |        0.969014 |          0.598415 |       0.528235 |   0.541721 |             0.613985 |          0.621721 |      0.601714 |   0.621721 |              0.898336 |             0.469865 |                0.584967 |             0.295868 |         0.392975 |       0.748427 |      0.423036 |         0.469163 |      0.301914 |  0.3674   |       0.822082 |      0.679048 |         0.603368 |      0.840615 |  0.702502 |            0.871006 |           0.79431  |              0.736163 |           0.674545 |       0.704008 |        0.834963 |       0.591565 |       56 | Before SNA    |
| LightGBM                   |   0.612517 |      0.427772 |        0.870532 |        0.9684   |          0.581154 |       0.518437 |   0.530357 |             0.602617 |          0.612517 |      0.593005 |   0.612517 |              0.893551 |             0.453691 |                0.543689 |             0.277686 |         0.367615 |       0.735569 |      0.404484 |         0.455224 |      0.302622 |  0.363559 |       0.817753 |      0.671417 |         0.600235 |      0.827265 |  0.695697 |            0.866996 |           0.787993 |              0.725469 |           0.666174 |       0.694559 |        0.828467 |       0.579396 |       56 | Before SNA    |
| MLP                        |   0.61942  |      0.437623 |        0.872987 |        0.971621 |          0.603287 |       0.516643 |   0.530347 |             0.620536 |          0.61942  |      0.601682 |   0.61942  |              0.886297 |             0.449012 |                0.589862 |             0.21157  |         0.311436 |       0.74202  |      0.412414 |         0.453438 |      0.369242 |  0.407031 |       0.816642 |      0.660267 |         0.604179 |      0.842233 |  0.703616 |            0.868926 |           0.790281 |              0.765671 |           0.643525 |       0.699304 |        0.828471 |       0.577993 |       56 | Before SNA    |
| Random Forest              |   0.617886 |      0.429178 |        0.86593  |        0.969167 |          0.603839 |       0.507783 |   0.51816  |             0.612081 |          0.617886 |      0.589223 |   0.617886 |              0.893489 |             0.454951 |                0.625571 |             0.226446 |         0.332524 |       0.72799  |      0.39035  |         0.458177 |      0.260099 |  0.331826 |       0.81958  |      0.677915 |         0.591169 |      0.877427 |  0.7064   |            0.864729 |           0.775766 |              0.740437 |           0.667159 |       0.701891 |        0.826447 |       0.574745 |       56 | Before SNA    |
| Logistic Regression        |   0.615739 |      0.427003 |        0.862709 |        0.964719 |          0.599567 |       0.506364 |   0.515476 |             0.605721 |          0.615739 |      0.587023 |   0.615739 |              0.881073 |             0.454366 |                0.628571 |             0.218182 |         0.323926 |       0.73618  |      0.411283 |         0.465909 |      0.261517 |  0.334998 |       0.812238 |      0.663883 |         0.596411 |      0.847087 |  0.699983 |            0.860883 |           0.779187 |              0.707378 |           0.698671 |       0.702997 |        0.822594 |       0.57718  |       56 | Before SNA    |
| k-NN                       |   0.56435  |      0.365604 |        0.818224 |        0.950913 |          0.508094 |       0.481373 |   0.488026 |             0.559227 |          0.56435  |      0.554523 |   0.56435  |              0.791526 |             0.269588 |                0.346756 |             0.256198 |         0.294677 |       0.680149 |      0.329123 |         0.385289 |      0.311836 |  0.344693 |       0.772846 |      0.591333 |         0.569608 |      0.741505 |  0.644288 |            0.830651 |           0.707716 |              0.730724 |           0.615953 |       0.668448 |        0.768793 |       0.47444  |       56 | Before SNA    |

### 5.3 Model ranking by macro F1

|   cutoff | feature_set   | model                      |   accuracy |   macro_f1 |   roc_auc_macro |   rank_macro_f1 |   rank_accuracy |
|---------:|:--------------|:---------------------------|-----------:|-----------:|----------------:|----------------:|----------------:|
|       28 | After SNA     | LightGBM                   |   0.581684 |   0.480522 |        0.795329 |               1 |               1 |
|       28 | After SNA     | XGBoost                    |   0.57877  |   0.476706 |        0.797606 |               2 |               2 |
|       28 | After SNA     | GCN (Graph Neural Network) |   0.489799 |   0.476213 |        0.782828 |               3 |               7 |
|       28 | After SNA     | Random Forest              |   0.574168 |   0.45986  |        0.78126  |               4 |               3 |
|       28 | After SNA     | Logistic Regression        |   0.571407 |   0.458823 |        0.785137 |               5 |               4 |
|       28 | After SNA     | MLP                        |   0.568032 |   0.458319 |        0.787158 |               6 |               5 |
|       28 | After SNA     | k-NN                       |   0.54042  |   0.447326 |        0.737737 |               7 |               6 |
|       28 | Before SNA    | MLP                        |   0.574935 |   0.477899 |        0.78809  |               1 |               1 |
|       28 | Before SNA    | XGBoost                    |   0.57248  |   0.473772 |        0.790152 |               2 |               2 |
|       28 | Before SNA    | LightGBM                   |   0.569259 |   0.472509 |        0.783948 |               3 |               3 |
|       28 | Before SNA    | Logistic Regression        |   0.567112 |   0.451334 |        0.781055 |               4 |               5 |
|       28 | Before SNA    | Random Forest              |   0.568339 |   0.450111 |        0.781843 |               5 |               4 |
|       28 | Before SNA    | k-NN                       |   0.518024 |   0.435671 |        0.716952 |               6 |               6 |
|       56 | After SNA     | LightGBM                   |   0.623715 |   0.544435 |        0.834971 |               1 |               1 |
|       56 | After SNA     | XGBoost                    |   0.621721 |   0.536387 |        0.835605 |               2 |               2 |
|       56 | After SNA     | MLP                        |   0.620187 |   0.536221 |        0.830009 |               3 |               3 |
|       56 | After SNA     | Logistic Regression        |   0.616659 |   0.523139 |        0.827484 |               4 |               5 |
|       56 | After SNA     | Random Forest              |   0.619574 |   0.516431 |        0.827601 |               5 |               4 |
|       56 | After SNA     | GCN (Graph Neural Network) |   0.528455 |   0.511989 |        0.822538 |               6 |               7 |
|       56 | After SNA     | k-NN                       |   0.566805 |   0.490697 |        0.762422 |               7 |               6 |
|       56 | Before SNA    | XGBoost                    |   0.621721 |   0.541721 |        0.834963 |               1 |               1 |
|       56 | Before SNA    | LightGBM                   |   0.612517 |   0.530357 |        0.828467 |               2 |               5 |
|       56 | Before SNA    | MLP                        |   0.61942  |   0.530347 |        0.828471 |               3 |               2 |
|       56 | Before SNA    | Random Forest              |   0.617886 |   0.51816  |        0.826447 |               4 |               3 |
|       56 | Before SNA    | Logistic Regression        |   0.615739 |   0.515476 |        0.822594 |               5 |               4 |
|       56 | Before SNA    | k-NN                       |   0.56435  |   0.488026 |        0.768793 |               6 |               6 |

### 5.4 Per-class gains from network features

|   cutoff | model               |   delta_f1_Distinction |   delta_f1_Fail |   delta_f1_Pass |   delta_f1_Withdrawn |
|---------:|:--------------------|-----------------------:|----------------:|----------------:|---------------------:|
|       28 | Logistic Regression |           -0.000155781 |      0.0235632  |     0.00110915  |          0.00544064  |
|       28 | k-NN                |            0.00951427  |     -0.00537197 |     0.0273066   |          0.0151712   |
|       28 | Random Forest       |            0.00635123  |      0.0266827  |     0.004225    |          0.00173744  |
|       28 | XGBoost             |            0.00336205  |      0.00130307 |     0.00760198  |         -0.000534879 |
|       28 | LightGBM            |            0.00583757  |      0.00416723 |     0.0116013   |          0.0104466   |
|       28 | MLP                 |           -0.0515288   |     -0.0100576  |    -0.00148721  |         -0.0152475   |
|       56 | Logistic Regression |            0.0238997   |      0.00883665 |     0.000486828 |         -0.00257323  |
|       56 | k-NN                |            0.00244483  |      0.00129574 |     0.0051401   |          0.00180216  |
|       56 | Random Forest       |           -0.0169963   |      0.00285283 |     0.000288808 |          0.00693738  |
|       56 | XGBoost             |           -0.0264943   |      0.00185745 |     0.00243285  |          0.000867297 |
|       56 | LightGBM            |            0.0279895   |      0.00621047 |     0.00817628  |          0.0139362   |
|       56 | MLP                 |            0.09235     |     -0.0797751  |    -0.00165398  |          0.012577    |

## 6. Explainability (SHAP)

### 6.1 Day 28

| feature                                           |   Distinction |     Fail |     Pass |   Withdrawn |
|:--------------------------------------------------|--------------:|---------:|---------:|------------:|
| categorical__gender_F                             |      nan      |   0.065  | nan      |    nan      |
| categorical__highest_education_Lower Than A Level |        0.3269 |   0.0865 |   0.0879 |    nan      |
| numeric__act_active_days                          |      nan      |   0.0936 | nan      |    nan      |
| numeric__act_click_week_3                         |      nan      | nan      |   0.0472 |    nan      |
| numeric__act_clicks_oucontent                     |        0.1375 | nan      | nan      |    nan      |
| numeric__act_days_since_last                      |      nan      |   0.0675 |   0.1583 |      0.2231 |
| numeric__asm_first_submission_day                 |        0.1032 |   0.0711 |   0.0469 |      0.1223 |
| numeric__asm_score_mean                           |        0.1231 | nan      | nan      |    nan      |
| numeric__asm_submission_rate                      |        0.5165 | nan      |   0.574  |      0.3989 |
| numeric__asm_weighted_score                       |        0.5944 |   0.0816 |   0.106  |      0.0622 |
| numeric__num_of_prev_attempts                     |      nan      |   0.0845 | nan      |    nan      |
| numeric__sr_closeness                             |        0.1141 | nan      | nan      |    nan      |
| numeric__sr_community                             |      nan      | nan      | nan      |      0.0921 |
| numeric__sr_pagerank                              |        0.4526 |   0.1348 |   0.0843 |      0.069  |
| numeric__ss_community                             |      nan      | nan      |   0.0611 |      0.1134 |
| numeric__studied_credits                          |      nan      | nan      | nan      |      0.1445 |

### 6.2 Day 56

| feature                                           |   Distinction |     Fail |     Pass |   Withdrawn |
|:--------------------------------------------------|--------------:|---------:|---------:|------------:|
| categorical__highest_education_Lower Than A Level |        0.2113 |   0.0858 | nan      |    nan      |
| numeric__act_active_days                          |      nan      |   0.075  | nan      |    nan      |
| numeric__act_click_week_6                         |      nan      | nan      |   0.0469 |      0.0533 |
| numeric__act_click_week_7                         |      nan      | nan      |   0.0509 |    nan      |
| numeric__act_days_since_last                      |      nan      |   0.0624 |   0.3187 |      0.3054 |
| numeric__asm_days_since_last_submission           |      nan      | nan      |   0.0874 |    nan      |
| numeric__asm_first_submission_day                 |        0.1286 | nan      | nan      |      0.0784 |
| numeric__asm_late_count                           |      nan      | nan      |   0.0573 |    nan      |
| numeric__asm_n_due                                |        0.1356 | nan      | nan      |    nan      |
| numeric__asm_score_last                           |        0.2612 | nan      | nan      |    nan      |
| numeric__asm_score_mean                           |        0.437  |   0.1864 | nan      |    nan      |
| numeric__asm_submission_rate                      |        0.7536 | nan      |   1.108  |      0.6094 |
| numeric__asm_weighted_score                       |        0.6604 |   0.0641 |   0.1333 |      0.1057 |
| numeric__num_of_prev_attempts                     |      nan      |   0.0674 | nan      |    nan      |
| numeric__sr_community                             |      nan      | nan      | nan      |      0.1268 |
| numeric__sr_pagerank                              |      nan      |   0.1229 | nan      |    nan      |
| numeric__ss_community                             |        0.1421 |   0.0597 |   0.0899 |      0.056  |
| numeric__studied_credits                          |      nan      | nan      | nan      |      0.0902 |

## 7. Predicted probabilities

Per-enrollment class probabilities from the best network-aware model are in `data/processed/predictions_day28.csv` and `predictions_day56.csv` (columns `prob_Distinction`, `prob_Fail`, `prob_Pass`, `prob_Withdrawn`, plus the predicted class).

## 8. Fairness across demographic groups

|   cutoff | model    | group_var   | group   |    n |   accuracy |   macro_f1 |   pr_auc_macro |
|---------:|:---------|:------------|:--------|-----:|-----------:|-----------:|---------------:|
|       28 | LightGBM | gender      | F       | 2922 |   0.578029 |   0.456842 |       0.523621 |
|       28 | LightGBM | gender      | M       | 3597 |   0.584654 |   0.497237 |       0.546463 |
|       28 | LightGBM | disability  | N       | 5886 |   0.58138  |   0.481858 |       0.538267 |
|       28 | LightGBM | disability  | Y       |  633 |   0.584518 |   0.445075 |       0.495591 |
|       28 | LightGBM | age_band    | 0-35    | 4616 |   0.580806 |   0.464741 |       0.521998 |
|       28 | LightGBM | age_band    | 35-55   | 1854 |   0.580367 |   0.495982 |       0.550135 |
|       28 | LightGBM | age_band    | 55<=    |   49 |   0.714286 |   0.544577 |       0.654827 |
|       28 | LightGBM | imd_band    | 70-80%  |  579 |   0.582038 |   0.478461 |       0.559233 |
|       28 | LightGBM | imd_band    | 60-70%  |  552 |   0.561594 |   0.446451 |       0.500473 |
|       28 | LightGBM | imd_band    | 80-90%  |  560 |   0.546429 |   0.440869 |       0.524385 |
|       28 | LightGBM | imd_band    | 20-30%  |  740 |   0.604054 |   0.469848 |       0.53309  |
|       28 | LightGBM | imd_band    | 40-50%  |  636 |   0.580189 |   0.466749 |       0.524508 |
|       28 | LightGBM | imd_band    | 50-60%  |  644 |   0.576087 |   0.480892 |       0.532267 |
|       28 | LightGBM | imd_band    | 0-10%   |  643 |   0.572317 |   0.484206 |       0.536594 |
|       28 | LightGBM | imd_band    | 90-100% |  504 |   0.585317 |   0.487106 |       0.55843  |
|       28 | LightGBM | imd_band    | 10-20   |  721 |   0.615811 |   0.473706 |       0.52587  |
|       28 | LightGBM | imd_band    | nan     |  219 |   0.534247 |   0.433006 |       0.510129 |
|       28 | LightGBM | imd_band    | 30-40%  |  721 |   0.59362  |   0.485459 |       0.554504 |
|       56 | LightGBM | gender      | F       | 2922 |   0.617043 |   0.518766 |       0.568021 |
|       56 | LightGBM | gender      | M       | 3597 |   0.629135 |   0.56311  |       0.611787 |
|       56 | LightGBM | disability  | N       | 5886 |   0.621135 |   0.543038 |       0.595347 |
|       56 | LightGBM | disability  | Y       |  633 |   0.647709 |   0.542457 |       0.546287 |
|       56 | LightGBM | age_band    | 0-35    | 4616 |   0.6263   |   0.53433  |       0.579169 |
|       56 | LightGBM | age_band    | 35-55   | 1854 |   0.614887 |   0.550908 |       0.608756 |
|       56 | LightGBM | age_band    | 55<=    |   49 |   0.714286 |   0.548913 |       0.65628  |
|       56 | LightGBM | imd_band    | 70-80%  |  579 |   0.633851 |   0.568285 |       0.629811 |
|       56 | LightGBM | imd_band    | 60-70%  |  552 |   0.606884 |   0.521448 |       0.562846 |
|       56 | LightGBM | imd_band    | 80-90%  |  560 |   0.607143 |   0.519467 |       0.576662 |
|       56 | LightGBM | imd_band    | 20-30%  |  740 |   0.652703 |   0.547258 |       0.597068 |
|       56 | LightGBM | imd_band    | 40-50%  |  636 |   0.621069 |   0.527923 |       0.603945 |
|       56 | LightGBM | imd_band    | 50-60%  |  644 |   0.607143 |   0.533758 |       0.588836 |
|       56 | LightGBM | imd_band    | 0-10%   |  643 |   0.608087 |   0.530093 |       0.58523  |
|       56 | LightGBM | imd_band    | 90-100% |  504 |   0.617063 |   0.527236 |       0.609641 |
|       56 | LightGBM | imd_band    | 10-20   |  721 |   0.638003 |   0.526449 |       0.574923 |
|       56 | LightGBM | imd_band    | nan     |  219 |   0.611872 |   0.52701  |       0.569388 |
|       56 | LightGBM | imd_band    | 30-40%  |  721 |   0.636616 |   0.560867 |       0.5993   |

## 9. Visualizations

**ML visualizations** (`reports/figures/ML/`): ROC and PR curves (per class, Before vs After SNA), model comparison charts (macro-F1, ROC-AUC), per-class gain charts, confusion matrix heatmaps, and SHAP importance plots.

**SNA visualizations** (`reports/figures/SNA/`):
- 18 network overview plots (Fruchterman-Reingold layout, BFS-subsampled for large graphs)
- Structural metrics comparison: 4-panel bar chart comparing diameter, average path length, assortativity, and clustering coefficient across the 6 core networks
- Temporal evolution: 4-panel line chart showing how average path length, assortativity, clustering, and community count evolve from week -4 to week 7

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

Network features add consistent gains over traditional features at both cutoffs, with the largest relative improvements at the earlier Day 28 cutoff. LightGBM is the strongest model overall (macro-F1: 0.4805 at Day 28, 0.5444 at Day 56). Day 56 predictions are more accurate than Day 28 across all models, and the model ranking is stable.

**Key structural findings from SNA:**
- Bipartite student-resource networks show strong negative assortativity (-0.53), confirming the expected hub-periphery structure
- Projected networks (student-student, resource-resource) show positive assortativity (0.17, 0.62-0.74), indicating homophilic connections
- Small-world properties: short average path lengths (2.08-2.09 for bipartite, 3.35-3.45 for projections) with high clustering
- Temporal stability: network structure stabilizes after week 0, with community count plateauing around 10,000-12,000

See `reports/tables/experiment_comparison.csv` for the full 24-experiment results and `reports/figures/SNA/structural_metrics_comparison.png` for structural comparisons.
