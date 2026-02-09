# CBIS-DDSM Mammography Classification (CPU) — ResNet18 + Grad-CAM

Benign (0) / Malignant (1) sınıflandırması. CPU üzerinde çalışacak şekilde tasarlandı.

## Results (Test)
- AUC: 0.7517
- Threshold: 0.30 (malignant recall odaklı)
- Malignant recall: 0.8293

## How to run
1) Prepare splits:
```bash
python src/prepare_labels_v3.py
##Train:
python src/train_resnet_cpu.py
##Plots:
python src/make_plots.py
##Grad-CAM:
python src/gradcam.py

