# Project 3 Discussion — Seoul Bike Sharing Demand

#### **Name:** Lucas Swearingen

#### **Course:** CPS 480 — Artificial Intelligence

My best regression model was **Ridge Regression (λ = 0.01)**, with a validation MAE of 285.765 bikes/hour and an MSE of 143618.984. It essentially tied with the Linear Regression (MAE 286.022, MSE 143632.938). With about 5,900 training rows and only 42 attributes, the model was not over-fitting, so ridge regresssion had little to fix and larger penalties made it worse. My best classification model was the **linear SVM** trained with the torchmetrics hinge loss, reaching 91.02% accuracy and 88.82% precision, just ahead of Logistic Regression (90.87% accuracy, 89.14% precision). Both beat the 50.55% majority-class baseline. The most useful predictors were **hour of day**, **temperature**, **humidity**, **season**, and **rainfall**. One-hot encoding the hour let the models learn the morning and evening commute peaks (6 PM adds about 161 bikes/hour, 8 AM about 103), while the 3–5 AM hours, winter, and rainfall were the strongest signals for low demand. One difficulty I encountered was the torchmetrics hinge loss itself because the public `BinaryHingeLoss` passes raw scores through a sigmoid, so the loss never reaches zero and the model does not learn a true SVM margin. I confirmed this with Claude and then trained with torchmetrics' internal hinge computation on the raw scores instead.

If I had more time, I would address the main weakness of a linear model on this data, since it predicts negative rentals for quiet night hours and under-predicts the busiest hours by 1,000+ bikes. This happens because demand depends on combinations of attributes, for example, the 6 PM peak is much larger on a warm summer weekday than on a winter holiday. I would try adding interaction terms such as hour × season, and training a small neural network like the practice's `RegressionNet` and `MLPClassifier`. I believe the model would generalize moderately well to future demand. When I retrained on December–September data and tested on the unseen October–November period, ridge R² held at 0.667 and the SVM still reached 89.0% accuracy, since the patterns it learned (commute peaks, cold and rain lowering demand) are stable. However, recall dropped to about 86–88%, and the model under-predicted most of October by roughly 4,000–6,000 bikes per day, because the training data contained only one autumn month. With only one year of data, the model also cannot capture longer-term trends such as the system adding stations or changes in commuting habits, so it would need to be retrained regularly.

---

## Results

All final results are on the **validation** set, which was not used for any
decisions. Hyperparameters were compared on the **test** set (70 / 15 / 15
train / test / validation split, as in the class practice).

### Data

![Target distribution and mean rentals by hour](figures/01_target_eda.png)

![Correlation of numeric attributes](figures/02_correlation.png)

### Regression

**Table 1.** Linear Regression learning-rate search (test set)

| Learning rate | MAE | MSE | RMSE | R² |
|---|---|---|---|---|
| **0.03** | **275.9** | **135,667** | **368.3** | **0.661** |
| 0.001 | 274.9 | 135,701 | 368.4 | 0.661 |
| 0.01 | 275.9 | 135,720 | 368.4 | 0.661 |

**Table 2.** Ridge Regression λ and learning-rate search (test set)

| λ | Learning rate | MAE | MSE | RMSE | R² |
|---|---|---|---|---|---|
| **0.01** | **0.03** | **275.4** | **135,619** | **368.3** | **0.662** |
| 0.01 | 0.01 | 275.4 | 135,637 | 368.3 | 0.662 |
| 0.001 | 0.03 | 275.8 | 135,666 | 368.3 | 0.661 |
| 0.01 | 0.001 | 274.6 | 135,675 | 368.3 | 0.661 |
| 0.001 | 0.001 | 274.9 | 135,695 | 368.4 | 0.661 |
| 0.001 | 0.01 | 275.9 | 135,706 | 368.4 | 0.661 |
| 0.1 | 0.01 | 274.9 | 137,218 | 370.4 | 0.658 |
| 0.1 | 0.03 | 274.9 | 137,218 | 370.4 | 0.658 |
| 0.1 | 0.001 | 274.8 | 137,333 | 370.6 | 0.657 |
| 1.0 | 0.01 | 315.8 | 178,233 | 422.2 | 0.555 |
| 1.0 | 0.03 | 315.8 | 178,233 | 422.2 | 0.555 |
| 1.0 | 0.001 | 315.8 | 178,236 | 422.2 | 0.555 |

**Table 3.** Final regression results (validation set, bikes per hour)

| Model | MAE | MSE | RMSE | R² |
|---|---|---|---|---|
| Baseline (predict train mean) | 529.9 | 426,866 | 653.3 | 0.000 |
| Linear Regression (lr = 0.03) | 286.0 | 143,633 | 379.0 | 0.663 |
| **Ridge Regression (λ = 0.01, lr = 0.03)** | **285.8** | **143,617** | **379.0** | **0.664** |

![Regression training loss](figures/03_regression_loss.png)

![Predicted vs. actual, validation set](figures/04_regression_pred_vs_actual.png)

### Classification

High demand = hourly count above the training median of 550 bikes.

**Table 4.** Logistic Regression learning-rate search (test set)

| Learning rate | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **0.03** | **0.9189** | **0.8969** | **0.9418** | **0.9188** |
| 0.01 | 0.9173 | 0.8954 | 0.9402 | 0.9173 |
| 0.001 | 0.9102 | 0.8939 | 0.9257 | 0.9095 |

**Table 5.** SVM λ and learning-rate search (test set)

| λ | Learning rate | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| **0.0001** | **0.03** | **0.9134** | **0.8885** | **0.9402** | **0.9137** |
| 0.0001 | 0.01 | 0.9102 | 0.8843 | 0.9386 | 0.9107 |
| 0.0001 | 0.001 | 0.9047 | 0.8854 | 0.9241 | 0.9043 |
| 0.001 | 0.001 | 0.9047 | 0.8854 | 0.9241 | 0.9043 |
| 0.001 | 0.01 | 0.9047 | 0.8750 | 0.9386 | 0.9057 |
| 0.001 | 0.03 | 0.9047 | 0.8750 | 0.9386 | 0.9057 |
| 0.01 | 0.001 | 0.9031 | 0.8815 | 0.9257 | 0.9031 |
| 0.01 | 0.01 | 0.8921 | 0.8534 | 0.9402 | 0.8947 |
| 0.01 | 0.03 | 0.8921 | 0.8534 | 0.9402 | 0.8947 |

**Table 6.** Final classification results (validation set; precision and recall
are for the "high" class)

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Baseline (majority class) | 0.5055 | 0.0000 | 0.0000 | 0.0000 |
| Logistic Regression (lr = 0.03) | 0.9087 | **0.8914** | 0.9283 | 0.9095 |
| **SVM (λ = 0.0001, lr = 0.03)** | **0.9102** | 0.8882 | **0.9363** | **0.9116** |

![Classification training loss](figures/05_classification_loss.png)

![Confusion matrices, validation set](figures/06_confusion_matrices.png)

### Feature importance

**Table 7.** Largest weights (attributes are normalized, so each weight is the
effect of a +1 standard deviation change)

| Ridge attribute | Bikes/hour | Logistic attribute | Log-odds of high |
|---|---|---|---|
| temperature | +195.0 | rainfall | −3.242 |
| humidity | −175.5 | hour_5 | −2.124 |
| hour_18 | +161.0 | hour_4 | −2.112 |
| season_Winter | −155.4 | season_Winter | −1.766 |
| dew_point | +106.0 | humidity | −1.146 |
| hour_8 | +103.1 | hour_3 | −1.062 |
| hour_19 | +99.6 | dew_point | +1.042 |
| hour_20 | +88.4 | temperature | +0.901 |
| hour_21 | +87.9 | solar_radiation | +0.690 |
| hour_4 | −75.4 | season_Spring | −0.619 |
| hour_22 | +71.4 | hour_2 | −0.583 |
| hour_5 | −71.0 | hour_18 | +0.551 |
| season_Summer | −68.2 | hour_8 | +0.504 |
| season_Spring | −67.5 | hour_6 | −0.460 |
| rainfall | −66.9 | snowfall | −0.429 |

![Top 15 weights](figures/07_feature_importance.png)

### Generalization to future demand

Models retrained on Dec 2017 – Sep 2018 (7,152 hours) with the same
hyperparameters and tested on the unseen Oct – Nov 2018 (1,313 hours).

**Table 8.** Ridge Regression: random split vs. future months

| | MAE | MSE | RMSE | R² |
|---|---|---|---|---|
| Random split (validation) | 285.8 | 143,617 | 379.0 | 0.664 |
| Future (Oct–Nov) | 231.5 | 104,890 | 323.9 | 0.667 |

**Table 9.** Classifiers: random split vs. future months

| | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic: random split (validation) | 0.9087 | 0.8914 | 0.9283 | 0.9095 |
| Logistic: future (Oct–Nov) | 0.8797 | 0.9721 | 0.8558 | 0.9102 |
| SVM: random split (validation) | 0.9102 | 0.8882 | 0.9363 | 0.9116 |
| SVM: future (Oct–Nov) | 0.8896 | 0.9669 | 0.8750 | 0.9187 |

![Daily forecast for Oct–Nov 2018](figures/08_future_forecast.png)

---

**AI Disclosure:** I used Claude Code in VSCode while completing this project. It helped write and restructure the PyTorch code in `Project3.ipynb` to follow the class practice notebooks, identified the sigmoid behavior of the torchmetrics hinge loss, and helped create an outline for this discussion. I reviewed the code, ran the notebook, and checked the results. I answered the discussion questions and input the results myself. 
