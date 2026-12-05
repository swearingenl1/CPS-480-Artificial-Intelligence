# Project 4 Discussion — Neural Networks and CNNs

#### **Name:** Lucas Swearingen

#### **Course:** CPS 480 — Artificial Intelligence

## Discussion

For Objective 1, I built the MLP and the CNN with the same structure. I used 4 weight layers, ReLU activations, and almost the same number of parameters. The CNN was slightly smaller with 220,234, while the MLP had 242,762. Since the models are about the same size, the difference in results comes from the type of layer. The MLP flattens each image into 784 separate inputs, while the CNN slides small 3×3 filters across the image and reuses the same weights at every position. Both models did best with a learning rate of 0.001, as shown in Table 2, but on the test set the CNN made 90 errors out of 10,000, which is a 99.10% accuracy, compared to the MLP's 216, or 97.84%, so it made 2.4 times fewer mistakes with fewer parameters (Table 3). The shift test explains why. When I moved every test digit 3 pixels without retraining, the MLP dropped to 60.5% accuracy while the CNN still got 85.2%, in Table 4. The learned-weights figure shows the same idea. Each MLP neuron learned a blurry whole-image template tied to fixed pixel positions, while the CNN's first-layer filters became small edge and stroke detectors that work anywhere in the image.

For Objective 2, Table 6 shows the directions that worked, which were the training recipe, regularization, and data augmentation. Simply training L0, the same small CNN, for 15 epochs with a cosine learning-rate schedule [8] lowered the CV error from 1.27% to 0.98%. L1 makes the network much wider and deeper in the VGG style [2], which brought it down to 0.648%. However, I encountered difficulty with overfitting because L1's training loss reached 0.0000 while its validation loss was 0.0385. This means the model had memorized the 40,000 training images. Adding BatchNorm and Dropout [3], [4] for L3 was the biggest single improvement, cutting the error to 0.447% and the validation loss in half to 0.0175. Adding random rotations, shifts, and zooms [5] in L4 gave the best CV error at 0.388%. Retrained on all 60,000 images, L4 made only 31 errors on the test set, meaning a 99.69% accuracy (Table 7). Three directions did not help. Switching to 5×5 filters, L2 nearly doubled the parameters from 2.33M to 4.36M and made each fold 32% slower. However, the error got slightly worse at 0.682%, probably because two stacked 3×3 filters already cover a 5×5 area. L5, the deeper ResNet [6] scored 0.400%, which ties L4 within the fold-to-fold variation (±0.03%) but took 1.8 times as long to train. The ensemble of the three cross-validation models [7] made 35 test errors, more than the single final model's 31, because each ensemble member only trained on 40,000 images instead of 60,000. If I had more time, I would run each variant with several random seeds so L4 and L5 could actually be told apart, train for more epochs, try stronger augmentation, and train the ensemble members on all 60,000 images so the ensemble had a fair chance to beat the single model.

---

## Results

All model choices (learning rate, best large-CNN variant) were made with
**3-fold stratified cross-validation** on the 60,000 MNIST training images
(train on 40,000 / validate on 20,000 per fold). The 10,000 official test
images were used only once, for the final models. The metric is **accuracy**
(the classes are balanced, 9.0–11.2% each), also reported as error rate, with
macro-F1 as a per-digit check. All models use cross-entropy loss and Adam with
batch size 128.

### Data

![Ten training examples of each digit](figures/01_samples.png)

![Share of each digit in the training set](figures/02_class_distribution.png)

### Objective 1 — MLP vs. CNN

Both networks have 4 weight layers (3 hidden + output) and ReLU activations.

**Table 1.** Architectures

| | Layer 1 | Layer 2 | Layer 3 | Output | Parameters |
|---|---|---|---|---|---|
| **MLP** | Dense 784 → 256 | Dense 256 → 128 | Dense 128 → 64 | Dense 64 → 10 | 242,762 |
| **CNN** | Conv 3×3, 32 filters + max-pool | Conv 3×3, 64 filters + max-pool | Dense 3136 → 64 | Dense 64 → 10 | 220,234 |

**Table 2.** Learning-rate search, 3-fold CV, 10 epochs  

| Model | Learning rate | CV accuracy (mean ± std) | CV error % | CV macro-F1 | Train loss (last epoch) | Val loss | Sec / fold |
|:------|:--------------|:-------------------------|-----------:|------------:|------------------------:|---------:|-----------:|
| MLP   | 0.01          | 0.9597 ± 0.0058          |     4.0270 |      0.9594 |                  0.0882 |   0.1973 |    12.7000 |
| MLP   | 0.001         | 0.9740 ± 0.0030          |     2.6000 |      0.9738 |                  0.0217 |   0.1071 |    11.8000 |
| MLP   | 0.0001        | 0.9575 ± 0.0013          |     4.2520 |      0.9571 |                  0.1183 |   0.1412 |    11.2000 |
| CNN   | 0.01          | 0.9705 ± 0.0095          |     2.9470 |      0.9704 |                  0.0693 |   0.1022 |    15.7000 |
| CNN   | 0.001         | 0.9873 ± 0.0009          |     1.2700 |      0.9872 |                  0.0096 |   0.0509 |    13.4000 |
| CNN   | 0.0001        | 0.9811 ± 0.0028          |     1.8930 |      0.9810 |                  0.0480 |   0.0610 |    13.3000 |

**Table 3.** Final MLP and CNN, retrained on all 60,000 images  

|     | Parameters | Learning rate | Epochs | CV accuracy     | Test accuracy | Test error % | Test errors (of 10,000) | Test macro-F1 | Train time (s) |
|:----|:-----------|:--------------|-------:|:----------------|--------------:|-------------:|------------------------:|--------------:|---------------:|
| MLP | 242,762    | 0.001         |     10 | 0.9740 ± 0.0030 |        0.9784 |         2.16 |                     216 |        0.9782 |           18.9 |
| CNN | 220,234    | 0.001         |     10 | 0.9873 ± 0.0009 |        0.9910 |         0.90 |                      90 |        0.9909 |           23.6 |

![MLP vs. CNN learning curves](figures/03_obj1_learning_curves.png)

![Confusion matrices, test set](figures/04_obj1_confusion.png)

**Table 4.** Test accuracy when every digit is shifted *k* pixels  

|   Shift (pixels) |    MLP |    CNN |
|-----------------:|-------:|-------:|
|                0 | 0.9784 | 0.9910 |
|                1 | 0.9613 | 0.9857 |
|                2 | 0.8549 | 0.9557 |
|                3 | 0.6046 | 0.8523 |
|                4 | 0.3523 | 0.6322 |
|                5 | 0.1983 | 0.4055 |

![Shift robustness](figures/05_shift_robustness.png)

![Learned first-layer weights](figures/06_learned_weights.png)

### Objective 2 — Very large CNN variants

All variants: Adam (lr = 0.001), cross-entropy, batch 128, 15 epochs, cosine
learning-rate schedule, 3-fold CV.

**Table 5.** Variants tested and why

| Variant | What changes | Why |
|---|---|---|
| **L0** Small CNN | Objective 1 CNN with the 15-epoch cosine recipe | Baseline that separates the effect of the training recipe from the architecture. |
| **L1** VGG wide + deep | 3 blocks × 2 conv layers (64-128-256 filters, 3×3) + Dense 512 | More filters = more feature detectors; more layers = more complex combinations. Two stacked 3×3 convs see a 5×5 area with fewer weights [2]. |
| **L2** VGG, 5×5 filters | L1 with 5×5 filters | Tests filter size; LeNet-5 used 5×5 filters on MNIST [1]. |
| **L3** VGG + BatchNorm + Dropout | L1 + BatchNorm, Dropout 0.25 per block / 0.5 before output | Reduce over-fitting of the large model [3], [4]. |
| **L4** L3 + data augmentation | Random rotation ±10°, shift ±2 px, zoom 0.9–1.1× | More varied training handwriting [5]. |
| **L5** ResNet-14 + augmentation | 13 conv layers in residual blocks + global average pooling | Tests a much deeper network; skip connections keep it trainable [6]. |

**Table 6.** 3-fold CV results  

| Variant               |   Parameters | CV accuracy (mean ± std)   |   CV error % |   CV macro-F1 |   Train loss (last epoch) |   Val loss |   Sec / fold |
|:----------------------|-------------:|:---------------------------|-------------:|--------------:|--------------------------:|-----------:|-------------:|
| L0 Small CNN          |      220,234 | 0.9902 ± 0.0004            |       0.9800 |        0.9901 |                    0.0014 |     0.0411 |      22.5000 |
| L1 VGG wide+deep      |    2,329,546 | 0.9935 ± 0.0003            |       0.6480 |        0.9935 |                    0.0000 |     0.0385 |      43.5000 |
| L2 VGG 5x5 filters    |    4,362,186 | 0.9932 ± 0.0006            |       0.6820 |        0.9931 |                    0.0001 |     0.0415 |      57.5000 |
| L3 VGG + BN + Dropout |    2,330,954 | 0.9955 ± 0.0003            |       0.4470 |        0.9955 |                    0.0027 |     0.0175 |      49.0000 |
| L4 L3 + augmentation  |    2,330,954 | 0.9961 ± 0.0003            |       0.3880 |        0.9961 |                    0.0119 |     0.0141 |      52.7000 |
| L5 ResNet-14 + aug    |    2,776,522 | 0.9960 ± 0.0003            |       0.4000 |        0.9960 |                    0.0063 |     0.0149 |      96.7000 |

![CV error of each variant](figures/07_obj2_cv_error.png)

![Validation curves of each variant](figures/08_obj2_learning_curves.png)

**Table 7.** Final test-set results  

|                                        |   Test accuracy |   Test error % |   Test errors (of 10,000) |   Test macro-F1 |
|:---------------------------------------|----------------:|---------------:|--------------------------:|----------------:|
| MLP (Obj 1)                            |          0.9784 |         2.1600 |                  216.0000 |          0.9782 |
| Small CNN (Obj 1)                      |          0.9910 |         0.9000 |                   90.0000 |          0.9909 |
| L4 L3 + augmentation (all 60k)         |          0.9969 |         0.3100 |                   31.0000 |          0.9969 |
| L4 L3 + augmentation - 3-fold ensemble |          0.9965 |         0.3500 |                   35.0000 |          0.9965 |

![Confusion matrix of the best model](figures/09_best_confusion.png)

![Misclassified test digits](figures/10_misclassified.png)

---

## References

[1] Y. LeCun, L. Bottou, Y. Bengio, and P. Haffner, "Gradient-based learning applied to document recognition," *Proceedings of the IEEE*, vol. 86, no. 11, pp. 2278–2324, 1998.

[2] K. Simonyan and A. Zisserman, "Very deep convolutional networks for large-scale image recognition," in *Proc. ICLR*, 2015. arXiv:1409.1556.

[3] S. Ioffe and C. Szegedy, "Batch normalization: Accelerating deep network training by reducing internal covariate shift," in *Proc. ICML*, 2015. arXiv:1502.03167.

[4] N. Srivastava, G. Hinton, A. Krizhevsky, I. Sutskever, and R. Salakhutdinov, "Dropout: A simple way to prevent neural networks from overfitting," *Journal of Machine Learning Research*, vol. 15, pp. 1929–1958, 2014.

[5] P. Y. Simard, D. Steinkraus, and J. C. Platt, "Best practices for convolutional neural networks applied to visual document analysis," in *Proc. ICDAR*, 2003.

[6] K. He, X. Zhang, S. Ren, and J. Sun, "Deep residual learning for image recognition," in *Proc. CVPR*, 2016. arXiv:1512.03385.

[7] D. Cireşan, U. Meier, and J. Schmidhuber, "Multi-column deep neural networks for image classification," in *Proc. CVPR*, 2012. arXiv:1202.2745.

[8] I. Loshchilov and F. Hutter, "SGDR: Stochastic gradient descent with warm restarts," in *Proc. ICLR*, 2017. arXiv:1608.03983. (cosine learning-rate schedule)

[9] D. P. Kingma and J. Ba, "Adam: A method for stochastic optimization," in *Proc. ICLR*, 2015. arXiv:1412.6980.

---

**AI Disclosure:** I used Claude Code in VSCode while completing this project. It helped write the PyTorch code in `Project4.ipynb` and set up the outline and tables of this discussion. I reviewed the code, ran the notebook in Google Colab, verified the results, and wrote the discussion myself.