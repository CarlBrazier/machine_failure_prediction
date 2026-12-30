# Results

Model: **logistic_regression**
Threshold mode: **f1**
Selected threshold: **0.7738**

## Threshold selection details
- balance_gap: 0.07074735564418233
- f1: 0.8947368421052632
- fn: 11
- fp: 5
- precision: 0.9315068493150684
- recall: 0.8607594936708861
- tn: 105
- tp: 68

## Metrics (validation/test depending on command)
- accuracy: 0.9153439153439153
- f1: 0.8947368421052632
- fn: 11.0
- fp: 5.0
- pr_auc: 0.9567900589935657
- precision: 0.9315068493150684
- recall: 0.8607594936708861
- roc_auc: 0.9578826237054086
- threshold_details: {'precision': 0.9315068493150684, 'recall': 0.8607594936708861, 'f1': 0.8947368421052632, 'balance_gap': 0.07074735564418233, 'tn': 105, 'fp': 5, 'fn': 11, 'tp': 68}
- threshold_mode: f1
- tn: 105.0
- tp: 68.0

## Notes
- Threshold choice should reflect operational costs (missed failures vs false alarms) and alert capacity.
