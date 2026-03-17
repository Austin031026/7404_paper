# Accuracy Gap Analysis (Paper vs Reproduction)

## Overall
- Compared points: 64
- Mean absolute error: 0.0104 (1.04 pct points)
- Max absolute error: 0.0334 (3.34 pct points)
- Within 10% threshold: 100.00%

## Dataset Summary
dataset  points  mean_abs_error  max_abs_error  within_10pct_ratio  mean_signed_error
    REC      64        0.010372       0.033416                 1.0          -0.006238

## Model Summary
   model  points  mean_abs_error  max_abs_error  within_10pct_ratio  mean_signed_error
   W.sim       4        0.019228       0.033416                 1.0          -0.019228
 R-words       4        0.015863       0.023818                 1.0           0.010279
Original       4        0.014931       0.014931                 1.0           0.014931
 EM-hard      16        0.013623       0.029037                 1.0          -0.011471
      NB      16        0.011464       0.024012                 1.0          -0.011464
 EM-soft      16        0.003361       0.011167                 1.0          -0.002980
 pure NB       4        0.002138       0.002138                 1.0          -0.002138

## Top 20 Largest Gaps
dataset    model    t  words  accuracy  paper_accuracy  abs_error  error_pct_point  within_10pct
    REC    W.sim <NA>     20  0.756281        0.789698   0.033416         3.341648          True
    REC  EM-hard   16     20  0.913735        0.942772   0.029037         2.903696          True
    REC  EM-hard   84     20  0.925461        0.949567   0.024107         2.410652          True
    REC  EM-hard  100     20  0.927973        0.952069   0.024096         2.409575          True
    REC       NB   16     20  0.918760        0.942772   0.024012         2.401183          True
    REC  R-words <NA>     30  0.925461        0.901643   0.023818         2.381773          True
    REC       NB   84     20  0.923786        0.947421   0.023635         2.363503          True
    REC       NB  100     20  0.923786        0.947421   0.023635         2.363503          True
    REC    W.sim <NA>     15  0.722781        0.744275   0.021495         2.149485          True
    REC  EM-hard   16     30  0.910385        0.931329   0.020944         2.094386          True
    REC  EM-hard   50     20  0.928811        0.949567   0.020756         2.075644          True
    REC    W.sim <NA>     30  0.793132        0.812613   0.019481         1.948093          True
    REC  R-words <NA>     20  0.927136        0.908438   0.018698         1.869792          True
    REC       NB   50     20  0.931323        0.949567   0.018244         1.824388          True
    REC  EM-hard   84     30  0.914573        0.931329   0.016756         1.675626          True
    REC       NB  100     15  0.931323        0.947421   0.016097         1.609734          True
    REC       NB   16     15  0.922111        0.938124   0.016013         1.601343          True
    REC  EM-hard   16     15  0.929648        0.945274   0.015626         1.562585          True
    REC  EM-hard  100     30  0.916248        0.931329   0.015081         1.508122          True
    REC Original <NA>     30  0.567504        0.552573   0.014931         1.493080          True

## Output Files
- figure3_style_reproduced.png
- figure3_style_paper_vs_reproduced.png
- accuracy_gap_by_dataset.csv
- accuracy_gap_by_model.csv
- accuracy_gap_by_dataset_model.csv
- accuracy_gap_top20.csv