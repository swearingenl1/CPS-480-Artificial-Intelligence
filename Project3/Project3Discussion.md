# Seoul Bike Sharing Demand — Predictive Modeling with PyTorch

**Name:** Lucas Swearingen
**Course:** CPS 480 — Artificial Intelligence

## Overview

This project uses the UCI Seoul Bike Sharing Demand dataset (hourly bike rentals
in Seoul from December 2017 to November 2018, with weather and holiday data) to
do two tasks in PyTorch:

1. **Regression:** predict the number of bikes rented in an hour, using Linear
   Regression and Ridge Regression.
2. **Classification:** predict whether demand is **high** (above the median
   hourly count) or **low**, using Logistic Regression and a linear SVM trained
   with the torchmetrics hinge loss.

Each of the four models is a single `nn.Linear` layer. They differ only in the
loss function and whether the weights are regularized. All code is in
`Project3.ipynb`.

## Data and Preprocessing

![Target distribution and mean rentals by hour](figures/01_target_eda.png)

![Correlation of numeric attributes](figures/02_correlation.png)

The raw data has 8,760 rows (one per hour for a full year) and 14 columns. The
target is heavily right-skewed: the median is about 500 bikes per hour, but the
maximum is 3,556. Of the numeric attributes, temperature has the strongest
correlation with rentals (0.56), followed by hour (0.43) and dew point (0.40).
Humidity, snowfall and rainfall are negatively correlated with rentals.

- **Removed non-functioning days.** On the 295 hours when the system was shut
  down, the count is always 0. Those zeros come from the outage, not from low
  demand, so I dropped these rows. That leaves **8,465** rows.
- **Hour is one-hot encoded.** Demand has two commute peaks (around 8 AM and
  6 PM). A single linear weight on `hour` can't fit that shape, but 23 hour
  dummy variables can. Season and day of week are also one-hot encoded.
  Holiday and weekend are 0/1 flags. This gives **42** features in total.
- **70 / 15 / 15 split** into train / validation / test (5,925 / 1,270 / 1,270
  rows, random, seed 42). I used the validation set only to choose λ. The test
  set is used only for the final numbers.
- **Standardization** uses the training-set mean and standard deviation only,
  so no information leaks from the validation or test sets. Because all
  features are on the same scale, the weight sizes can be compared directly
  (see Feature Importance).
- **Classification label:** 1 if the count is above the training median of
  **548** bikes per hour, otherwise 0. The training set is 50.0% high and
  50.0% low.

## Models

| Model | Loss | Regularization | Optimizer | LR | Epochs | Batch |
|---|---|---|---|---|---|---|
| Linear Regression | MSE | none | Adam | 0.01 | 200 | 256 |
| Ridge Regression | MSE + λ‖w‖² | λ = 0.01 (from {0.001, 0.01, 0.1, 1}) | Adam | 0.01 | 200 | 256 |
| Logistic Regression | BCEWithLogits | none | Adam | 0.01 | 200 | 256 |
| Linear SVM | torchmetrics hinge + λ‖w‖² | λ = 0.0001 (from {0.0001, 0.001, 0.01}) | Adam | 0.01 | 200 | 256 |

The regression target was standardized during training, and predictions were
converted back to bikes per hour before computing MAE and MSE.

**Note on the hinge loss.** torchmetrics' public `BinaryHingeLoss` applies a
sigmoid to any score outside [0, 1]. This makes sense for an evaluation
metric, but it means the loss never reaches zero and the model no longer
learns a margin the way an SVM should. To get true SVM training, I called
torchmetrics' internal hinge functions (`_binary_hinge_loss_update` and
`_hinge_loss_compute`) on the raw scores. This is the same torchmetrics code
without the sigmoid step. As a check, for the scores [5, −5, 0.5] with labels
[1, 0, 1], the correct hinge loss is (0 + 0 + 0.5) / 3 = **0.167**. The raw-score
version returns exactly that, while the public `BinaryHingeLoss` returns
**0.464**.

### Choosing λ (validation set)

| Ridge λ | MAE | MSE | R² |
|---|---|---|---|
| 0.001 | 276.9 | 130,555 | 0.674 |
| **0.01** | **276.4** | **130,463** | **0.674** |
| 0.1 | 274.2 | 131,699 | 0.671 |
| 1.0 | 310.9 | 174,014 | 0.566 |

| SVM λ | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **0.0001** | **0.9315** | **0.9239** | **0.9345** | **0.9292** |
| 0.001 | 0.9291 | 0.9222 | 0.9313 | 0.9267 |
| 0.01 | 0.9260 | 0.9071 | 0.9427 | 0.9246 |

For both models, the smallest penalties work best, and a large penalty (λ = 1
for ridge) clearly hurts. With 5,925 training rows and only 42 features, the
model is not over-fitting much, so there is little for regularization to fix.

## Regression Results

Test set, in bikes per hour:

| Model | MAE | MSE | RMSE | R² |
|---|---|---|---|---|
| Baseline (predict train mean) | 512.4 | 401,419 | 633.6 | 0.000 |
| Linear Regression | 292.5 | 148,449 | 385.3 | 0.630 |
| **Ridge Regression (λ = 0.01)** | **291.5** | **147,821** | **384.5** | **0.632** |

![Regression loss curves](figures/03_regression_loss.png)

Both models converge within about 5 epochs, and validation loss stays flat
after that, so 200 epochs is more than enough. Validation loss sits slightly
below training loss, which is just random variation between the splits, not a
sign of a problem.

![Predicted vs. actual](figures/04_regression_pred_vs_actual.png)

The predicted-vs-actual plots show the main weakness of a linear model on this
data. For very quiet hours it often predicts negative rentals (as low as about
−500), and for the busiest hours (2,500+ bikes) it under-predicts by
1,000 or more. The points form a curve, not a straight line, which shows the
real relationship is not linear.

## Classification Results

Test set:

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Baseline (majority class) | 0.4961 | 0.0000 | 0.0000 | 0.0000 |
| Logistic Regression | 0.9087 | 0.8982 | 0.9234 | 0.9106 |
| **Linear SVM (λ = 0.0001)** | **0.9126** | **0.8989** | **0.9312** | **0.9148** |

The baseline here predicts "low" for every hour (the training set is 50/50, and
"low" is very slightly more common). That is why its precision is 0: it never
predicts "high" at all.

![Classification loss curves](figures/05_classification_loss.png)

![Confusion matrices](figures/06_confusion_matrices.png)

## Feature Importance

Because every feature was standardized, each weight shows how much the
prediction changes when that feature increases by one standard deviation.

![Top 15 standardized weights](figures/07_feature_importance.png)

| Ridge (bikes/hr per +1 std) | | Logistic (log-odds per +1 std) | |
|---|---|---|---|
| humidity | −197.5 | hour_4 | −1.969 |
| temperature | +179.8 | rainfall | −1.916 |
| hour_18 | +165.5 | hour_5 | −1.910 |
| season_Winter | −154.8 | season_Winter | −1.764 |
| dew_point | +142.4 | humidity | −1.335 |
| hour_8 | +103.0 | hour_3 | −1.185 |
| hour_19 | +97.8 | dew_point | +1.175 |
| hour_20 | +84.7 | temperature | +0.776 |
| hour_21 | +82.8 | solar_radiation | +0.695 |
| season_Spring | −72.9 | hour_18 | +0.667 |

## Generalization to Future Demand

The random split lets the model train on some hours from the same days it is
tested on, which makes the scores look better than a real forecast would be. To
simulate forecasting, I retrained on December 2017 – September 2018 and tested
on October – November 2018 (1,313 hours the model never saw), using the same λ
values chosen above.

| Ridge | MAE | MSE | R² |
|---|---|---|---|
| Random split | 291.5 | 147,821 | 0.632 |
| Future (Oct–Nov) | 229.7 | 106,394 | 0.662 |

| Classifier | Accuracy | Precision | Recall |
|---|---|---|---|
| Logistic — random split | 0.9087 | 0.8982 | 0.9234 |
| Logistic — future (Oct–Nov) | 0.8873 | 0.9667 | 0.8714 |
| SVM — random split | 0.9126 | 0.8989 | 0.9312 |
| SVM — future (Oct–Nov) | 0.8949 | 0.9627 | 0.8864 |

![Daily forecast for Oct–Nov 2018](figures/08_future_forecast.png)

## Discussion

My best regression model was **Ridge Regression (λ = 0.01)**, with a test MAE
of 291.5 bikes/hour and an MSE of 147,821 (R² = 0.632). However, it was
essentially tied with plain Linear Regression (MAE 292.5, MSE 148,449). With
5,925 training rows and only 42 features, the unregularized model was not
over-fitting, so ridge had little to fix, and larger penalties (λ = 1) made it
worse. My best classification model was the **linear SVM** trained with the
torchmetrics hinge loss: it reached 91.3% accuracy and 89.9% precision,
slightly ahead of Logistic Regression (90.9% accuracy, 89.8% precision). Both
far outperform the 49.6% majority-class baseline. The most useful predictors
were **hour of day**, **temperature**, **humidity**, **season** and
**rainfall**. The commute hours (8 AM and 6–9 PM) add 80–165 bikes/hour in the
ridge model, the early-morning hours 3–5 AM are the strongest signal for low
demand in the logistic model, and winter lowers demand by about 155
bikes/hour. Rain and humidity lower demand, while warmth and sunshine raise it.

One difficulty I ran into was the requirement to use the torchmetrics hinge
loss. The public `BinaryHingeLoss` silently passes raw scores through a
sigmoid, so the loss can never reach zero and the model would not learn a
proper SVM margin. I had to verify this with a small hand-computed example and
then call torchmetrics' internal hinge function on the raw scores instead. A
second limitation shows up in the predicted-vs-actual plot. A linear model
predicts negative rentals for quiet night hours and under-predicts busy hours
by 1,000+ bikes, because demand depends on combinations of features (for
example, the 6 PM peak is much larger on a warm summer weekday than on a winter
holiday). With more time, I would try predicting log(count) so predictions
cannot go negative, add interaction terms such as hour × season and
hour × weekend, and try a small neural network (an MLP with a hidden layer)
or tree-based models that can learn these non-linear patterns directly. I would
also add recent-demand features, such as the count from the previous hour or
the same hour the previous day.

I think the model would generalize **moderately well** to future demand, with
some caveats. When I retrained on December–September and tested on the unseen
October–November period, ridge MAE was 229.7 (October–November is a quieter
time of year, so the errors are smaller in bikes), R² stayed at 0.662, and the
SVM still reached 89.5% accuracy. However, precision rose to about 96% while
recall dropped to about 87–89%. In other words, the model predicted "high" less
often than it should have, and the daily forecast plot shows it under-predicted
early October by roughly 4,000–5,000 bikes per day. This makes sense: the
training data contains only a single autumn month (September). It also missed
several sudden one-day drops in demand. The patterns it learned (commute peaks,
cold and rain lowering demand) are stable and should carry forward. But one
year of data cannot capture longer-term trends such as the bike-share system
growing, adding new stations, or changes in how people commute, so I would
expect accuracy to drift over time unless the model is retrained regularly.
