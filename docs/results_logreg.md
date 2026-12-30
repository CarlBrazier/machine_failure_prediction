# Results

Model: **logistic_regression**
Threshold mode: **f1**
Selected threshold: **0.7940**

## Threshold selection details
- balance_gap: 0.08368495077355831
- f1: 0.9006622516556292
- fn: 11
- fp: 4
- precision: 0.9444444444444444
- recall: 0.8607594936708861
- tn: 106
- tp: 68

## Metrics (validation/test depending on command)
- accuracy: 0.9206349206349206
- f1: 0.9006622516556292
- fn: 11.0
- fp: 4.0
- pr_auc: 0.9572935118605994
- precision: 0.9444444444444444
- recall: 0.8607594936708861
- roc_auc: 0.9600690448791714
- threshold_details: {'precision': 0.9444444444444444, 'recall': 0.8607594936708861, 'f1': 0.9006622516556292, 'balance_gap': 0.08368495077355831, 'tn': 106, 'fp': 4, 'fn': 11, 'tp': 68}
- threshold_mode: f1
- tn: 106.0
- tp: 68.0

## Notes
- Threshold choice should reflect operational costs (missed failures vs false alarms) and alert capacity.
