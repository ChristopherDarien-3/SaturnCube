# Benchmarks

Results of `benchmarks/run.py` on small datasets that ship with scikit-learn, so that anyone can reproduce them without a download. They are published to show how SaturnCube models compare with simple baselines, **including where the neural models do not win**. This page is generated from `benchmarks/results/*.json` by `benchmarks/render.py`.

## Method

- Each model is trained and tested once per seed (5 seeds). A seed changes both the train/test split and the initial weights, so the `±` is the spread over seeds. The split holds out 25% of the rows for testing (stratified by class for classification), which is `sc.benchmark`'s default.
- **vs best baseline** is the paired difference, over the same splits, against the better of the two baselines (a scaled logistic or ridge regression, and a class-prior or train-mean model). A `~` means the difference is no larger than its own spread: within noise, not a win.
- Neural models use their own default settings (for example 60 epochs); nothing was tuned per dataset. The classical learners (`decision_tree`, `naive_bayes`, `random_forest`) are SaturnCube's own NumPy implementations, also at defaults.
- **Memory above start** is the increase in the process's peak resident memory over its level after SaturnCube, PyTorch and the data were loaded (about 620 MB here, not counted). Each model runs in its own process. Even the NumPy-only classical learners show about 153 MB: that is the benchmark harness itself (baselines, evaluation), so compare models with each other, not with zero.
- Failures are kept: a model that fails to run is shown as failed, not dropped.

**Hardware and software** (one machine, CPU only): Linux-6.18.44-fc-v1782-x86_64-with-glibc2.39; Intel(R) Xeon(R) Processor @ 2.30GHz, 1 logical core(s), 3.9 GB RAM; Python 3.12.3, PyTorch 2.15.0+cu132, NumPy 2.5.4, SaturnCube 0.8.0. Run on 2026-12-15.

## Iris

scikit-learn bundled dataset (150 rows, 4 features, 3 classes). 5 seeds.

| model | accuracy | log loss | vs best baseline | fit s | parameters | memory above start (MB) | runs ok |
|---|---|---|---|---|---|---|---|
| mlp | 0.956 ± 0.037 | 0.109 ± 0.080 | +0.000 ± 0.020 ~ | 0.129 | 9,091 | 159.2 | 5/5 |
| resnet | 0.944 ± 0.039 | 0.344 ± 0.310 | -0.011 ± 0.015 ~ | 0.379 | 134,403 | 160.6 | 5/5 |
| kan | 0.961 ± 0.042 | 0.097 ± 0.034 | +0.006 ± 0.012 ~ | 0.207 | 1,008 | 159.6 | 5/5 |
| decision_tree | 0.939 ± 0.036 | 2.111 ± 1.251 | -0.017 ± 0.058 ~ | 0.001 | - | 153.2 | 5/5 |
| naive_bayes | 0.961 ± 0.042 | 0.113 ± 0.113 | +0.006 ± 0.012 ~ | 0.000 | - | 153.1 | 5/5 |
| random_forest | 0.944 ± 0.039 | 0.102 ± 0.055 | -0.011 ± 0.042 ~ | 0.025 | - | 153.4 | 5/5 |
| scaled logistic regression *(baseline)* | 0.956 ± 0.042 | 0.166 ± 0.040 | - | 0.005 | - | - | 5/5 |
| class prior *(baseline)* | 0.333 ± 0.000 | 1.099 ± 0.000 | - | 0.000 | - | - | 5/5 |

**Reading.** Best accuracy: kan, naive_bayes (0.961; a tie to three decimals). Ahead of the best baseline beyond noise: none. Behind it beyond noise: none. Within noise of it: mlp, resnet, kan, decision_tree, naive_bayes, random_forest.

## Wine

scikit-learn bundled dataset (178 rows, 13 features, 3 classes). 5 seeds.

| model | accuracy | log loss | vs best baseline | fit s | parameters | memory above start (MB) | runs ok |
|---|---|---|---|---|---|---|---|
| mlp | 0.964 ± 0.025 | 0.070 ± 0.055 | -0.022 ± 0.016 | 0.158 | 10,243 | 159.1 | 5/5 |
| resnet | 0.973 ± 0.029 | 0.132 ± 0.133 | -0.013 ± 0.020 ~ | 0.429 | 135,555 | 160.6 | 5/5 |
| kan | 0.964 ± 0.012 | 0.080 ± 0.015 | -0.022 ± 0.022 ~ | 0.314 | 2,304 | 159.6 | 5/5 |
| decision_tree | 0.938 ± 0.029 | 2.149 ± 1.001 | -0.049 ± 0.024 | 0.003 | - | 153.2 | 5/5 |
| naive_bayes | 0.978 ± 0.022 | 0.108 ± 0.101 | -0.009 ± 0.025 ~ | 0.000 | - | 153.2 | 5/5 |
| random_forest | 0.978 ± 0.022 | 0.149 ± 0.024 | -0.009 ± 0.025 ~ | 0.045 | - | 153.2 | 5/5 |
| scaled logistic regression *(baseline)* | 0.987 ± 0.012 | 0.072 ± 0.017 | - | 0.006 | - | - | 5/5 |
| class prior *(baseline)* | 0.400 ± 0.000 | 1.085 ± 0.000 | - | 0.000 | - | - | 5/5 |

**Reading.** Best accuracy: scaled logistic regression (0.987). Ahead of the best baseline beyond noise: none. Behind it beyond noise: mlp, decision_tree. Within noise of it: resnet, kan, naive_bayes, random_forest.

## Breast cancer

scikit-learn bundled dataset (569 rows, 30 features, 2 classes). 5 seeds.

| model | accuracy | log loss | vs best baseline | fit s | parameters | memory above start (MB) | runs ok |
|---|---|---|---|---|---|---|---|
| mlp | 0.976 ± 0.008 | 0.273 ± 0.110 | +0.008 ± 0.008 | 0.341 | 12,354 | 159.1 | 5/5 |
| resnet | 0.969 ± 0.009 | 0.263 ± 0.056 | +0.001 ± 0.008 ~ | 1.045 | 137,602 | 160.4 | 5/5 |
| kan | 0.972 ± 0.011 | 0.155 ± 0.078 | +0.004 ± 0.014 ~ | 0.724 | 4,608 | 159.7 | 5/5 |
| decision_tree | 0.932 ± 0.015 | 2.335 ± 0.504 | -0.035 ± 0.005 | 0.011 | - | 153.0 | 5/5 |
| naive_bayes | 0.932 ± 0.015 | 0.788 ± 0.229 | -0.035 ± 0.026 | 0.000 | - | 153.0 | 5/5 |
| random_forest | 0.958 ± 0.022 | 0.302 ± 0.196 | -0.010 ± 0.024 ~ | 0.132 | - | 155.9 | 5/5 |
| scaled logistic regression *(baseline)* | 0.968 ± 0.014 | 0.096 ± 0.032 | - | 0.005 | - | - | 5/5 |
| class prior *(baseline)* | 0.627 ± 0.000 | 0.661 ± 0.000 | - | 0.000 | - | - | 5/5 |

**Reading.** Best accuracy: mlp (0.976). Ahead of the best baseline beyond noise: mlp. Behind it beyond noise: decision_tree, naive_bayes. Within noise of it: resnet, kan, random_forest.

## Digits (flat pixels)

scikit-learn bundled dataset (1797 rows, 64 pixel features, 10 classes). 5 seeds.

| model | accuracy | log loss | vs best baseline | fit s | parameters | memory above start (MB) | runs ok |
|---|---|---|---|---|---|---|---|
| mlp | 0.978 ± 0.003 | 0.113 ± 0.024 | +0.008 ± 0.006 | 1.006 | 17,226 | 158.1 | 5/5 |
| resnet | 0.978 ± 0.003 | 0.111 ± 0.020 | +0.008 ± 0.007 | 3.173 | 142,986 | 160.7 | 5/5 |
| kan | 0.970 ± 0.006 | 0.098 ± 0.028 | +0.001 ± 0.005 ~ | 2.083 | 10,656 | 164.8 | 5/5 |
| decision_tree | 0.833 ± 0.020 | 4.292 ± 0.635 | -0.136 ± 0.022 | 0.146 | - | 155.2 | 5/5 |
| naive_bayes | 0.834 ± 0.032 | 3.052 ± 0.504 | -0.135 ± 0.030 | 0.001 | - | 156.3 | 5/5 |
| random_forest | 0.968 ± 0.015 | 0.349 ± 0.012 | -0.001 ± 0.018 ~ | 1.819 | - | 184.5 | 5/5 |
| scaled logistic regression *(baseline)* | 0.969 ± 0.006 | 0.106 ± 0.015 | - | 0.014 | - | - | 5/5 |
| class prior *(baseline)* | 0.102 ± 0.000 | 2.302 ± 0.000 | - | 0.000 | - | - | 5/5 |

**Reading.** Best accuracy: mlp, resnet (0.978; a tie to three decimals). Ahead of the best baseline beyond noise: mlp, resnet. Behind it beyond noise: decision_tree, naive_bayes. Within noise of it: kan, random_forest.

## Digits (8x8 images)

the same digits as 8x8 images (1797 rows, 10 classes). 5 seeds.

| model | accuracy | log loss | vs best baseline | fit s | parameters | memory above start (MB) | runs ok |
|---|---|---|---|---|---|---|---|
| cnn | 0.992 ± 0.003 | 0.027 ± 0.013 | +0.023 ± 0.007 | 10.091 | 77,754 | 183.0 | 5/5 |
| scaled logistic regression *(baseline)* | 0.969 ± 0.006 | 0.106 ± 0.015 | - | 0.015 | - | - | 5/5 |
| class prior *(baseline)* | 0.102 ± 0.000 | 2.302 ± 0.000 | - | 0.000 | - | - | 5/5 |

**Reading.** Best accuracy: cnn (0.992). Ahead of the best baseline beyond noise: cnn. Behind it beyond noise: none. Within noise of it: none.

## Diabetes (regression)

scikit-learn bundled dataset (442 rows, 10 features, a numeric disease-progression target). 5 seeds.

| model | R² | RMSE | vs best baseline | fit s | parameters | memory above start (MB) | runs ok |
|---|---|---|---|---|---|---|---|
| mlp | 0.410 ± 0.066 | 56.703 ± 2.135 | -0.031 ± 0.055 ~ | 0.069 | 9,729 | 158.1 | 5/5 |
| resnet | 0.378 ± 0.076 | 58.230 ± 2.696 | -0.063 ± 0.032 | 0.321 | 134,913 | 160.6 | 5/5 |
| kan | 0.432 ± 0.076 | 55.583 ± 2.879 | -0.008 ± 0.036 ~ | 0.191 | 1,584 | 159.1 | 5/5 |
| scaled ridge regression *(baseline)* | 0.441 ± 0.068 | 55.193 ± 2.279 | - | 0.041 | - | - | 5/5 |
| train mean *(baseline)* | -0.004 ± 0.004 | 74.153 ± 2.806 | - | 0.000 | - | - | 5/5 |

**Reading.** Best R²: scaled ridge regression (0.441). Ahead of the best baseline beyond noise: none. Behind it beyond noise: resnet. Within noise of it: mlp, kan.

## Defined but not run

These suites need a download, which the maintainers' environment did not have, so **no results are published for them**. Their code path is tested with stand-in data. Run them yourself and open an issue with the numbers:

- `python benchmarks/run.py --suite mnist` — OpenML mnist_784 (70,000 rows of 784 pixels); needs a download
- `python benchmarks/run.py --suite fashion_mnist` — OpenML Fashion-MNIST (70,000 rows of 784 pixels); needs a download
- `python benchmarks/run.py --suite california_housing` — scikit-learn fetch_california_housing (20,640 rows); needs a download

Also **not done**: a real time-series dataset (none ships with scikit-learn), GPU timings, memory measured on the GPU, and experiments with tuned hyperparameters. The datasets here are tiny: do not generalise the rankings to larger problems.

## Reproduce

```bash no-run
python benchmarks/run.py --all --seeds 5      # about six minutes on one CPU core
python benchmarks/render.py                  # rewrite this page from the results
```
