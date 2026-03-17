# Accuracy Gap Analysis (Paper vs Reproduction)

## Overall
- Compared points: 64
- Mean absolute error: 0.0237 (2.37 pct points)
- Max absolute error: 0.0839 (8.39 pct points)
- Within 10% threshold: 100.00%

## Dataset Summary
dataset  points  mean_abs_error  max_abs_error  within_10pct_ratio  mean_signed_error
   TALK      64         0.02371       0.083911                 1.0           0.007456

## Model Summary
   model  points  mean_abs_error  max_abs_error  within_10pct_ratio  mean_signed_error
 pure NB       4        0.083835       0.083911                 1.0           0.083835
Original       4        0.068155       0.068155                 1.0           0.068155
 R-words       4        0.034408       0.047530                 1.0           0.034408
   W.sim       4        0.017869       0.045213                 1.0          -0.012440
      NB      16        0.017250       0.052871                 1.0          -0.013961
 EM-hard      16        0.014484       0.035723                 1.0          -0.010541
 EM-soft      16        0.012038       0.032013                 1.0           0.010837

## Top 20 Largest Gaps
dataset    model    t  words  accuracy  paper_accuracy  abs_error  error_pct_point  within_10pct
   TALK  pure NB <NA>     15  0.933402        0.849491   0.083911         8.391095          True
   TALK  pure NB <NA>     30  0.933402        0.849593   0.083809         8.380904          True
   TALK  pure NB <NA>      5  0.933402        0.849593   0.083809         8.380904          True
   TALK  pure NB <NA>     20  0.933402        0.849593   0.083809         8.380904          True
   TALK Original <NA>     20  0.511885        0.443731   0.068155         6.815461          True
   TALK Original <NA>     15  0.511885        0.443731   0.068155         6.815461          True
   TALK Original <NA>      5  0.511885        0.443731   0.068155         6.815461          True
   TALK Original <NA>     30  0.511885        0.443731   0.068155         6.815461          True
   TALK       NB   84     20  0.748975        0.801847   0.052871         5.287113          True
   TALK  R-words <NA>     20  0.743852        0.696322   0.047530         4.753043          True
   TALK    W.sim <NA>     15  0.510246        0.555459   0.045213         4.521297          True
   TALK       NB  100     20  0.756148        0.798502   0.042355         4.235487          True
   TALK  EM-hard   84     20  0.769467        0.805191   0.035723         3.572347          True
   TALK  R-words <NA>      5  0.650615        0.616581   0.034033         3.403329          True
   TALK  EM-hard   84     15  0.756148        0.788955   0.032807         3.280702          True
   TALK  EM-hard  100     15  0.753074        0.785610   0.032537         3.253666          True
   TALK  R-words <NA>     15  0.696721        0.664328   0.032394         3.239379          True
   TALK  EM-soft   50     15  0.817623        0.785610   0.032013         3.201252          True
   TALK  EM-hard  100     20  0.771516        0.801847   0.030330         3.033015          True
   TALK  EM-hard   16     30  0.756148        0.782744   0.026596         2.659649          True

## Output Files
- figure3_style_reproduced.png
- figure3_style_paper_vs_reproduced.png
- accuracy_gap_by_dataset.csv
- accuracy_gap_by_model.csv
- accuracy_gap_by_dataset_model.csv
- accuracy_gap_top20.csv