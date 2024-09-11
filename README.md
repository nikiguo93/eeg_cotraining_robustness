# EEG_cotraining
Code for co-training ResNet50 backbone model on human EEG to improve adversarial robustness. The paper is accepted by ECCV human inspired computer vision workshop 2024 and available at: [Limited but consistent gains in adversarial
robustness by co-training object recognition
models with human EEG](https://www.arxiv.org/pdf/2409.03646)
# Dependencies (python 3.9)
- torch
- torchvision
- numpy
- matplotlib
- scipy
- foolbox 3.x
# Repository structure
-DataPreparition provides .ipynb file to create EEG-image pairs for training and validating, shuffled biological EEG and random EEG for ablation study.
- Model_training provides scripts for EEG co-training.
- Robustness_evaluation contains scripts for adversarial robustness evaluation.
- Correlation_analysis contains scripts for measuring correlation between EEG prediction accracy and adversarial robustness gain.
# Image-EEG pairs
- (A.T. Gifford, et.al) [A large and rich EEG dataset for modeling human visual object recognition](https://osf.io/3jk45/)
