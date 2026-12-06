# Machine Learning Analysis

**English** · [Español](README.es.md)

Two end-to-end analyses with pandas and scikit-learn: customer segmentation with unsupervised learning, and medical diagnosis with supervised classifiers. The focus is on the reasoning behind each decision (preprocessing, choice of hyperparameters, model evaluation) rather than on the code alone.

## 1. Customer segmentation (`01_customer_segmentation.ipynb`)

**Problem.** Find groups of customers of a shopping mall from their annual income and spending score (200 customers).

**Approach.**
- Exploratory analysis of the numerical and categorical variables.
- Min–max scaling, since k-means is distance-based and both variables must have the same weight.
- Number of clusters chosen with three criteria: the elbow method, the silhouette index and the Davies–Bouldin index.
- k-means compared with agglomerative clustering (Ward linkage).

**Results.** All three criteria agree on $k = 5$, with a silhouette of 0.56. Both algorithms find the same five customer profiles: an average group, high income with high spending, high income with low spending, low income with high spending, and low income with low spending.

![Customer segments](figures/customer_segments.png)

## 2. Lower back pain diagnosis (`02_back_pain_classification.ipynb`)

**Problem.** Classify 310 patients as `Abnormal` or `Normal` from 12 biomechanical measurements of the spine and pelvis. The classes are imbalanced (68 % / 32 %).

**Approach.**
- Class balance, correlations with the target and pairwise separability.
- Decision tree (entropy criterion), with `min_samples_split` tuned using validation curves. The tree's structure and feature importances are then analysed.
- k-NN and a multilayer perceptron on standardized data, with the number of neighbours and the $L_2$ regularization coefficient tuned the same way.
- 10-fold cross-validation, with macro-averaged precision, recall and F1, the per-class report and the confusion matrix.

**Results** (10-fold cross-validation):

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Decision tree (`min_samples_split = 55`) | 0.826 | 0.827 | 0.790 | 0.794 |
| k-NN ($k = 21$) | 0.771 | 0.793 | 0.739 | 0.738 |
| MLP ($\alpha = 1$) | 0.803 | 0.812 | 0.784 | 0.783 |

The decision tree performs best and is also the easiest model to interpret. Most of the signal comes from a single threshold on `degree_spondylolisthesis`: with that question alone, the tree already classifies 77.7 % of the training set correctly. The `Normal` class is the harder one (recall 0.69), because many healthy patients overlap with mild pathological cases.

## Running

```bash
pip install -r requirements.txt
jupyter notebook
```

The datasets are in `data/`. The notebooks are written in Spanish and are saved with their outputs, so they can be read directly on GitHub.

## Context

Based on coursework for the Artificial Intelligence II course of the Double Degree in Mathematics and Computer Science at Universidad Complutense de Madrid. The datasets are the public *Mall Customers* and *Lower Back Pain Symptoms* datasets.
