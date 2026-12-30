# Results

Model: **lightgbm**
Threshold mode: **f1**
Selected threshold: **0.9892**

## Threshold selection details
- balance_gap: 0.04590717299578051
- f1: 0.8831168831168831
- fn: 11
- fp: 7
- precision: 0.9066666666666666
- recall: 0.8607594936708861
- tn: 103
- tp: 68

## Metrics (validation/test depending on command)
- accuracy: 0.873015873015873
- f1: 0.8260869565217391
- fn: 22.0
- fp: 2.0
- pr_auc: 0.9589580756738273
- precision: 0.9661016949152542
- recall: 0.7215189873417721
- roc_auc: 0.9683544303797469
- threshold: 0.9891527477247967
- tn: 108.0
- tp: 57.0

## Notes
- Threshold choice should reflect operational costs (missed failures vs false alarms) and alert capacity.
