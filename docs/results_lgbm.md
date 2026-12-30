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
- accuracy: 0.9047619047619048
- f1: 0.8831168831168831
- fn: 11.0
- fp: 7.0
- pr_auc: 0.9437460674355984
- precision: 0.9066666666666666
- recall: 0.8607594936708861
- roc_auc: 0.9457997698504028
- threshold_details: {'precision': 0.9066666666666666, 'recall': 0.8607594936708861, 'f1': 0.8831168831168831, 'balance_gap': 0.04590717299578051, 'tn': 103, 'fp': 7, 'fn': 11, 'tp': 68}
- threshold_mode: f1
- tn: 103.0
- tp: 68.0

## Notes
- Threshold choice should reflect operational costs (missed failures vs false alarms) and alert capacity.
