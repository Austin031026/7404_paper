# Accuracy Gap Analysis (Paper vs Reproduction)

## Overall
- Compared points: 64
- Mean absolute error: 0.0189 (1.89 pct points)
- Max absolute error: 0.0732 (7.32 pct points)
- Within 10% threshold: 100.00%

## Dataset Summary
dataset  points  mean_abs_error  max_abs_error  within_10pct_ratio  mean_signed_error
    SCI      64         0.01889       0.073237                 1.0           0.003444

## Model Summary
   model  points  mean_abs_error  max_abs_error  within_10pct_ratio  mean_signed_error
   W.sim       4        0.039092       0.073237                 1.0           0.039092
      NB      16        0.025222       0.062840                 1.0          -0.014416
 EM-hard      16        0.019412       0.038872                 1.0           0.000366
Original       4        0.016653       0.016653                 1.0           0.016653
 R-words       4        0.014350       0.027107                 1.0           0.011044
 EM-soft      16        0.012305       0.035785                 1.0           0.010032
 pure NB       4        0.004381       0.004381                 1.0           0.004381

## Top 20 Largest Gaps
dataset   model    t  words  accuracy  paper_accuracy  abs_error  error_pct_point  within_10pct
    SCI   W.sim <NA>      5  0.601180        0.527943   0.073237         7.323727          True
    SCI      NB   16      5  0.850759        0.913599   0.062840         6.283974          True
    SCI      NB   16     15  0.865936        0.924632   0.058696         5.869590          True
    SCI   W.sim <NA>     20  0.769815        0.720957   0.048858         4.885767          True
    SCI EM-hard   16     15  0.888702        0.927573   0.038872         3.887174          True
    SCI EM-hard  100     30  0.952782        0.916540   0.036242         3.624242          True
    SCI EM-hard   84     30  0.955312        0.919115   0.036197         3.619677          True
    SCI EM-soft   50     30  0.957841        0.922057   0.035785         3.578484          True
    SCI EM-hard   16      5  0.892074        0.927573   0.035499         3.549906          True
    SCI EM-soft  100     30  0.956155        0.922057   0.034098         3.409850          True
    SCI      NB   16     20  0.899663        0.933084   0.033421         3.342150          True
    SCI EM-soft   84     30  0.955312        0.922057   0.033255         3.325533          True
    SCI      NB   50      5  0.886172        0.919115   0.032943         3.294320          True
    SCI      NB  100     30  0.940978        0.910657   0.030321         3.032092          True
    SCI   W.sim <NA>     30  0.803541        0.773897   0.029644         2.964420          True
    SCI      NB   84     30  0.946037        0.916540   0.029497         2.949706          True
    SCI EM-hard   50     30  0.948567        0.919115   0.029451         2.945140          True
    SCI EM-hard   16     20  0.912310        0.941542   0.029232         2.923199          True
    SCI R-words <NA>     30  0.907251        0.880144   0.027107         2.710732          True
    SCI      NB   50     15  0.906408        0.930515   0.024107         2.410660          True

## Output Files
- figure3_style_reproduced.png
- figure3_style_paper_vs_reproduced.png
- accuracy_gap_by_dataset.csv
- accuracy_gap_by_model.csv
- accuracy_gap_by_dataset_model.csv
- accuracy_gap_top20.csv