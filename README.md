# Neural Network Labs

Course labs on neural networks, written in Python with TensorFlow/Keras and run on Kaggle.

| Notebook | Task | Result |
|---|---|---|
| `01_cats_vs_dogs_dense_networks.ipynb` | Dense networks (1, 2, 3 layers, and a regularised one) on 64×64 cat/dog images | About 61 % test accuracy at best, close to chance. It shows why raw-pixel dense networks fail on images and why CNNs are needed. |
| `02_heart_disease_and_temperature_forecasting.ipynb` (part 1) | MLP predicting heart disease from clinical data (Heart Failure Prediction, 918 patients) | 88.4 % test accuracy on 138 patients |
| `02_heart_disease_and_temperature_forecasting.ipynb` (part 2) | MLP, SimpleRNN and LSTM forecasting a **simulated** temperature-sensor series, against a naive baseline | LSTM: 0.53 °C MAE vs 0.73 °C for the naive baseline (about 27 % lower) |

## What is in each notebook

**01: cats vs dogs.** 1,000 labelled images, split 640 / 160 / 200. Compares networks of increasing depth, checks the parameter counts by hand against Keras, and looks at the misclassified images.

**02, part 1: heart disease.** Zeros in `Cholesterol` and `RestingBP` are treated as missing values and filled with the training-set median (no leakage from validation or test data). A "cholesterol missing" flag is added as a feature. Categorical variables are one-hot encoded, and the split is stratified 70 / 15 / 15. A grid over network size (3 sizes) and learning rate (3 values) is compared on validation accuracy.

**02, part 2: temperature forecasting.** A synthetic series (daily and weekly cycles plus noise) is windowed and used to compare an MLP, a SimpleRNN and an LSTM with window lengths of 6, 48 and 144 steps. Results (test MAE in °C):

| Window | Naive | MLP | SimpleRNN | LSTM |
|---|---|---|---|---|
| 6 | 0.719 | 0.625 | 0.628 | 0.628 |
| 48 | 0.726 | 0.576 | 0.564 | 0.531 |
| 144 | 0.728 | 0.677 | 0.573 | 0.526 |

## Limits
- The temperature data is **simulated**, not recorded from a real sensor. The added noise (σ = 0.6 °C) sets a floor of about 0.48 °C on the error, and the LSTM is close to it.
- All results come from a single run with one random seed, so small differences (for example MLP vs SimpleRNN at window 48) are within noise.
- The heart-disease test set is small (138 patients), and the MLP has not been compared with simple baselines such as logistic regression.

## Data
The datasets are not included. Heart Failure Prediction is on Kaggle (fedesoriano). The cat/dog images come from a Kaggle dataset I used for the course.

## Run
Python 3 with `tensorflow`, `scikit-learn`, `pandas`, `numpy` and `matplotlib`. Open the notebooks on Kaggle or locally and change the data paths at the top.
