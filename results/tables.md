### Metrics - host view

| model   | experiment            | subset             |     n |   accuracy |   precision |   recall |     f1 |    fpr |    auc |
|:--------|:----------------------|:-------------------|------:|-----------:|------------:|---------:|-------:|-------:|-------:|
| RF      | E1 in-distribution    | all                | 49185 |     0.8599 |      0.9335 |   0.7247 | 0.8160 | 0.0387 | 0.8966 |
| RF      | E1 in-distribution    | mendeley           |  2254 |     0.7378 |      0.8081 |   0.6139 | 0.6977 | 0.1417 | 0.8224 |
| RF      | E1 in-distribution    | phiusiil           | 46931 |     0.8658 |      0.9403 |   0.7309 | 0.8225 | 0.0343 | 0.8995 |
| RF      | E3 static on new data | all                | 49964 |     0.8448 |      0.8374 |   0.8559 | 0.8465 | 0.1662 | 0.8941 |
| RF      | E2 cross-dataset      | mendeley->phiusiil | 46931 |     0.7582 |      0.7308 |   0.6833 | 0.7062 | 0.1863 | 0.8158 |
| RF      | E2 cross-dataset      | phiusiil->mendeley |  2254 |     0.6517 |      0.6836 |   0.5464 | 0.6073 | 0.2458 | 0.7068 |
| XGB     | E1 in-distribution    | all                | 49185 |     0.8569 |      0.9409 |   0.7107 | 0.8097 | 0.0335 | 0.8979 |
| XGB     | E1 in-distribution    | mendeley           |  2254 |     0.7130 |      0.7871 |   0.5725 | 0.6628 | 0.1505 | 0.7899 |
| XGB     | E1 in-distribution    | phiusiil           | 46931 |     0.8638 |      0.9491 |   0.7184 | 0.8178 | 0.0285 | 0.9023 |
| XGB     | E3 static on new data | all                | 49964 |     0.8059 |      0.8285 |   0.7714 | 0.7989 | 0.1596 | 0.8881 |
| XGB     | E2 cross-dataset      | mendeley->phiusiil | 46931 |     0.7432 |      0.6952 |   0.7057 | 0.7004 | 0.2290 | 0.8083 |
| XGB     | E2 cross-dataset      | phiusiil->mendeley |  2254 |     0.6575 |      0.6992 |   0.5356 | 0.6065 | 0.2240 | 0.7175 |

### Metrics - full view

| model   | experiment            | subset             |     n |   accuracy |   precision |   recall |     f1 |    fpr |    auc |
|:--------|:----------------------|:-------------------|------:|-----------:|------------:|---------:|-------:|-------:|-------:|
| RF      | E1 in-distribution    | all                | 49185 |     0.9844 |      0.9765 |   0.9873 | 0.9819 | 0.0178 | 0.9967 |
| RF      | E1 in-distribution    | mendeley           |  2254 |     0.7795 |      0.6950 |   0.9847 | 0.8149 | 0.4199 | 0.9429 |
| RF      | E1 in-distribution    | phiusiil           | 46931 |     0.9942 |      0.9989 |   0.9875 | 0.9932 | 0.0008 | 0.9977 |
| RF      | E3 static on new data | all                | 49964 |     0.9771 |      0.9702 |   0.9843 | 0.9772 | 0.0302 | 0.9959 |
| RF      | E2 cross-dataset      | mendeley->phiusiil | 46931 |     0.8273 |      0.9648 |   0.6166 | 0.7523 | 0.0166 | 0.8675 |
| RF      | E2 cross-dataset      | phiusiil->mendeley |  2254 |     0.4947 |      0.4938 |   0.9964 | 0.6603 | 0.9930 | 0.6320 |
| XGB     | E1 in-distribution    | all                | 49185 |     0.9860 |      0.9812 |   0.9861 | 0.9836 | 0.0142 | 0.9975 |
| XGB     | E1 in-distribution    | mendeley           |  2254 |     0.8185 |      0.7398 |   0.9748 | 0.8412 | 0.3333 | 0.9506 |
| XGB     | E1 in-distribution    | phiusiil           | 46931 |     0.9940 |      0.9991 |   0.9868 | 0.9929 | 0.0007 | 0.9984 |
| XGB     | E3 static on new data | all                | 49964 |     0.9779 |      0.9743 |   0.9817 | 0.9780 | 0.0259 | 0.9960 |
| XGB     | E2 cross-dataset      | mendeley->phiusiil | 46931 |     0.8325 |      0.9588 |   0.6333 | 0.7628 | 0.0201 | 0.8636 |
| XGB     | E2 cross-dataset      | phiusiil->mendeley |  2254 |     0.4942 |      0.4935 |   0.9955 | 0.6599 | 0.9930 | 0.6565 |

### Static vs updated (host view), mean over quarters 2025Q2-2026Q4

| model   | strategy   |     f1 |    fpr |   precision |   recall |   accuracy |
|:--------|:-----------|-------:|-------:|------------:|---------:|-----------:|
| RF      | static     | 0.8390 | 0.1643 |      0.8364 |   0.8426 |     0.8393 |
| RF      | updated    | 0.8728 | 0.1203 |      0.8787 |   0.8692 |     0.8744 |
| XGB     | static     | 0.8106 | 0.1590 |      0.8319 |   0.7919 |     0.8165 |
| XGB     | updated    | 0.8732 | 0.1096 |      0.8873 |   0.8614 |     0.8759 |