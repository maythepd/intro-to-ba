# Five-model monitoring study replay

The following historical metrics describe independent simulated outcomes and stress batches, not observed customer churn. Current execution instructions: [README](../README.md#7-model-monitoring).

## Measured study and replay tables


Original held-out study (1,000 test rows; threshold 0.5):


| Model | AUC | AP | F1 | Precision | Recall | Accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| LR | 0.5985 | 0.2590 | 0.3570 | 0.2307 | 0.7892 | 0.4200 |
| RF | 0.8213 | 0.5760 | 0.5469 | 0.5833 | 0.5147 | 0.8260 |
| XGBOOST | 0.8372 | 0.6060 | 0.3389 | 0.2040 | 1.0000 | 0.2040 |


Synthetic classifier batches (N=2,000 and coverage=100% each; normal AP baseline pools 6,000 rows):


| Model | Batch | AUC | AP | Normal AP | AP drop | F1 | Recall | Prevalence | Predicted + | TN/FP/FN/TP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| xgboost | normal_01 | 0.5842 | 0.3364 | 0.3439 | N/A | 0.4381 | 1.0000 | 0.2805 | 1.0000 | 0/1439/0/561 |
| lr | normal_01 | 0.6643 | 0.3844 | 0.3941 | N/A | 0.4966 | 0.8503 | 0.2805 | 0.6800 | 556/883/84/477 |
| rf | normal_01 | 0.5963 | 0.3478 | 0.3560 | N/A | 0.3052 | 0.2549 | 0.2805 | 0.1880 | 1206/233/418/143 |
| xgboost | normal_02 | 0.5946 | 0.3477 | 0.3439 | N/A | 0.4320 | 1.0000 | 0.2755 | 1.0000 | 0/1449/0/551 |
| lr | normal_02 | 0.6565 | 0.3735 | 0.3941 | N/A | 0.4768 | 0.8494 | 0.2755 | 0.7060 | 505/944/83/468 |
| rf | normal_02 | 0.6102 | 0.3548 | 0.3560 | N/A | 0.3128 | 0.2632 | 0.2755 | 0.1880 | 1218/231/406/145 |
| xgboost | normal_03 | 0.6034 | 0.3531 | 0.3439 | N/A | 0.4454 | 1.0000 | 0.2865 | 1.0000 | 0/1427/0/573 |
| lr | normal_03 | 0.6813 | 0.4317 | 0.3941 | N/A | 0.4917 | 0.8307 | 0.2865 | 0.6815 | 540/887/97/476 |
| rf | normal_03 | 0.6141 | 0.3694 | 0.3560 | N/A | 0.2974 | 0.2339 | 0.2865 | 0.1640 | 1233/194/439/134 |
| xgboost | engagement_shift | 0.5598 | 0.4128 | 0.3439 | -0.0690 | 0.5401 | 1.0000 | 0.3700 | 1.0000 | 0/1260/0/740 |
| lr | engagement_shift | 0.6531 | 0.4878 | 0.3941 | -0.0937 | 0.5667 | 0.8784 | 0.3700 | 0.7770 | 356/904/90/650 |
| rf | engagement_shift | 0.5802 | 0.4291 | 0.3560 | -0.0731 | 0.3064 | 0.2284 | 0.3700 | 0.1815 | 1066/194/571/169 |
| xgboost | friction_shift | 0.5889 | 0.4456 | 0.3439 | -0.1017 | 0.5565 | 1.0000 | 0.3855 | 1.0000 | 0/1229/0/771 |
| lr | friction_shift | 0.6686 | 0.5140 | 0.3941 | -0.1200 | 0.5934 | 0.8223 | 0.3855 | 0.6830 | 497/732/137/634 |
| rf | friction_shift | 0.5944 | 0.4470 | 0.3560 | -0.0911 | 0.2883 | 0.2075 | 0.3855 | 0.1695 | 1050/179/611/160 |


Fixed segmentation (N=2,000; intrinsic eval N=600; normal baseline is median of three normal batches):


| Model | Batch | Silhouette | Normal silhouette | Silhouette drop | DBI | CHI | p95 distance | Outlier share | Share JS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| kmeans | normal_01 | 0.1575 | 0.1575 | 0.0000 | 1.8986 | 102.4532 | 1.0923 | 0.0505 | 0.0071 |
| hierarchical | normal_01 | 0.1480 | 0.1480 | 0.0000 | 1.8986 | 98.3721 | 1.1158 | 0.0505 | 0.0070 |
| kmeans | normal_02 | 0.1608 | 0.1575 | -0.0033 | 1.8958 | 98.3574 | 1.0786 | 0.0555 | 0.0216 |
| hierarchical | normal_02 | 0.1523 | 0.1480 | -0.0043 | 1.8857 | 94.7183 | 1.1102 | 0.0510 | 0.0199 |
| kmeans | normal_03 | 0.1500 | 0.1575 | 0.0075 | 1.9349 | 95.6019 | 1.0994 | 0.0495 | 0.0167 |
| hierarchical | normal_03 | 0.1410 | 0.1480 | 0.0070 | 1.9344 | 92.5324 | 1.1362 | 0.0530 | 0.0173 |
| kmeans | engagement_shift | 0.0085 | 0.1575 | 0.1491 | 1.5834 | 43.1427 | 1.1604 | 0.0840 | 0.5780 |
| hierarchical | engagement_shift | 0.1603 | 0.1480 | -0.0123 | 1.9119 | 80.7066 | 1.1631 | 0.0800 | 0.5139 |
| kmeans | friction_shift | 0.1838 | 0.1575 | -0.0263 | 1.8734 | 97.8966 | 1.3367 | 0.0975 | 0.5639 |
| hierarchical | friction_shift | 0.1831 | 0.1480 | -0.0351 | 1.8475 | 97.6438 | 1.3124 | 0.0880 | 0.5668 |

