# Accuracy Gap Analysis (Paper vs Reproduction)

## Overall
- Compared points: 64
- Mean absolute error: 0.0413 (4.13 pct points)
- Max absolute error: 0.1261 (12.61 pct points)
- Within 10% threshold: 92.19%

## Dataset Summary
dataset  points  mean_abs_error  max_abs_error  within_10pct_ratio  mean_signed_error
   COMP      64        0.041332       0.126138            0.921875          -0.037764

## Model Summary
   model  points  mean_abs_error  max_abs_error  within_10pct_ratio  mean_signed_error
      NB      16        0.055325       0.126138              0.9375          -0.055325
 EM-hard      16        0.050723       0.094157              1.0000          -0.050723
 EM-soft      16        0.045209       0.117994              0.7500          -0.045203
   W.sim       4        0.020747       0.079171              1.0000          -0.019622
 R-words       4        0.016255       0.022952              1.0000           0.014584
Original       4        0.012553       0.012553              1.0000           0.012553
 pure NB       4        0.006728       0.006728              1.0000          -0.006728

## Top 20 Largest Gaps
dataset   model    t  words  accuracy  paper_accuracy  abs_error  error_pct_point  within_10pct
   COMP      NB   16     15  0.589237        0.715375   0.126138        12.613795         False
   COMP EM-soft  100      5  0.508174        0.626168   0.117994        11.799384         False
   COMP EM-soft   16     15  0.513624        0.629471   0.115847        11.584669         False
   COMP EM-soft   16      5  0.515668        0.629471   0.113803        11.380310         False
   COMP EM-soft   84      5  0.513624        0.626168   0.112544        11.254425         False
   COMP      NB   50     15  0.614441        0.709239   0.094798         9.479757          True
   COMP EM-hard  100      5  0.538147        0.632304   0.094157         9.415711          True
   COMP      NB   84     15  0.617166        0.709239   0.092073         9.207277          True
   COMP      NB   84      5  0.561989        0.651657   0.089668         8.966775          True
   COMP EM-hard   16     15  0.565395        0.654959   0.089564         8.956420          True
   COMP EM-hard   16      5  0.549728        0.632304   0.082577         8.257673          True
   COMP   W.sim <NA>     30  0.553134        0.632304   0.079171         7.917074          True
   COMP EM-hard   84      5  0.560627        0.635607   0.074980         7.497999          True
   COMP EM-soft  100     20  0.572207        0.645045   0.072838         7.283808          True
   COMP      NB  100      5  0.554496        0.626168   0.071672         7.167231          True
   COMP EM-hard   50     15  0.599455        0.667700   0.068245         6.824517          True
   COMP      NB   16      5  0.598093        0.654959   0.056867         5.686665          True
   COMP EM-hard   84     15  0.619210        0.673836   0.054626         5.462642          True
   COMP EM-hard   16     20  0.613760        0.667700   0.053940         5.393999          True
   COMP      NB   50      5  0.602180        0.654959   0.052779         5.277946          True

## Output Files
- figure3_style_reproduced.png
- figure3_style_paper_vs_reproduced.png
- accuracy_gap_by_dataset.csv
- accuracy_gap_by_model.csv
- accuracy_gap_by_dataset_model.csv
- accuracy_gap_top20.csv