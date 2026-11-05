# Project 4 Discussion — Neural Networks on MNIST

#### **Name:** Lucas Swearingen

#### **Course:** CPS 480 — Artificial Intelligence

<!--
Write ~1–2 paragraphs here (replace this comment). Address:
  1. Differences between the MLP and CNN in implementation and results
     (same 4 weight layers / ~220–245k parameters; Table 3 test accuracy;
      Figure 5 shift test; Figure 6 learned weights).
  2. One difficulty you encountered.
  3. What you would try next with more time.
  4. Which Objective 2 directions worked and which did not (Table 5, Figures 7–8).
Numbers to quote come from tables.md / results.json produced by the notebook.
-->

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

**Table 2.** Learning-rate search, 3-fold CV, 10 epochs (paste `obj1_lr_search` from `tables.md`)

| Model | Learning rate | CV accuracy (mean ± std) | CV error % | CV macro-F1 | Train loss (last epoch) | Val loss | Sec / fold |
|---|---|---|---|---|---|---|---|
| MLP | 0.01 | | | | | | |
| MLP | 0.001 | | | | | | |
| MLP | 0.0001 | | | | | | |
| CNN | 0.01 | | | | | | |
| CNN | 0.001 | | | | | | |
| CNN | 0.0001 | | | | | | |

**Table 3.** Final MLP and CNN, retrained on all 60,000 images (paste `obj1_test`)

| Model | Learning rate | CV accuracy | Test accuracy | Test error % | Test errors (of 10,000) | Test macro-F1 | Train time (s) |
|---|---|---|---|---|---|---|---|
| MLP | | | | | | | |
| CNN | | | | | | | |

![MLP vs. CNN learning curves](figures/03_obj1_learning_curves.png)

![Confusion matrices, test set](figures/04_obj1_confusion.png)

**Table 4.** Test accuracy when every digit is shifted *k* pixels (paste `obj1_shift`)

| Shift (pixels) | MLP | CNN |
|---|---|---|
| 0 | | |
| 1 | | |
| 2 | | |
| 3 | | |
| 4 | | |
| 5 | | |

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

**Table 6.** 3-fold CV results (paste `obj2_cv_summary`)

| Variant | Parameters | CV accuracy (mean ± std) | CV error % | CV macro-F1 | Train loss (last epoch) | Val loss | Sec / fold |
|---|---|---|---|---|---|---|---|
| L0 Small CNN | | | | | | | |
| L1 VGG wide+deep | | | | | | | |
| L2 VGG 5x5 filters | | | | | | | |
| L3 VGG + BN + Dropout | | | | | | | |
| L4 L3 + augmentation | | | | | | | |
| L5 ResNet-14 + aug | | | | | | | |

![CV error of each variant](figures/07_obj2_cv_error.png)

![Validation curves of each variant](figures/08_obj2_learning_curves.png)

**Table 7.** Final test-set results (paste `final_test`)

| Model | Test accuracy | Test error % | Test errors (of 10,000) | Test macro-F1 |
|---|---|---|---|---|
| MLP (Obj 1) | | | | |
| Small CNN (Obj 1) | | | | |
| Best variant (trained on all 60k) | | | | |
| Best variant — 3-fold ensemble [7] | | | | |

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

**AI Disclosure:** I used Claude Code in VSCode while completing this project. It helped write the PyTorch code in `Project4.ipynb` and set up the outline and tables of this discussion. I reviewed the code, ran the notebook in Google Colab, checked the results, and wrote the discussion myself. <!-- edit to match what you actually did -->
