# JESA: Jointly Estimated Semantic Augmentation

Code for **Jointly Estimated Semantic Augmentation Loss for Long-Tailed Classification**.
The [supplementary material](docs/supplementary.pdf) contains the full results and the experimental details.

Implicit semantic data augmentation (ISDA) adds a closed-form penalty to the softmax loss. The penalty needs the mean and
the covariance of every class. In long-tailed data, a tail class may have fewer than ten images, and both estimates are
then poor. Noise in the training means also makes tail classes look farther from the other classes than they are.

Jointly estimated semantic augmentation (JESA) estimates these quantities from all classes together:

- a pooled covariance `S`, the within-class covariance over all classes;
- a mean correction for all classes together. It estimates the noise of the class means from random splits of the training
  images and shrinks the directions in which the classes differ by little more than this noise.

For a feature `h` with label `y`, the training logit of class `k` is

```
w_k·(h + m_y) + b_k + log(n_k / N) + c/2 · (w_k − w_y)ᵀ S (w_k − w_y)
```

with `n_k` images in class `k`, `N` images in total, the augmentation strength `c` and the class shift `m_y`. The shift is
half of the full correction. Class shift, class prior and variance penalty belong to the training loss only. Prediction uses
`w_k·h + b_k`. Only `c` and the L2 weight are tuned, and the loss uses nothing but the training images of the task.

## Architecture

![Training and prediction with JESA. Before training, the features of all training images give one pooled covariance and the shift of every class. During training, the class shift is added to the feature, and a variance penalty from the pooled covariance is added to the logits. Prediction uses only the encoder and the linear classifier](docs/architecture.png)

The example images are from [BloodMNIST](https://medmnist.com) (CC BY 4.0). The figure shows the setting with a frozen encoder.

- **Joint estimation** (`jesa.means`, `jesa.penalties`): once before training, the training features give the pooled
  covariance and the class shifts. When the encoder is fine-tuned, both are recomputed after every epoch.
- **Loss** (`jesa.losses`, `jesa.heads`): the class shift is added to the feature, and the log prior and the variance penalty
  are added to the logits. The gradient updates only the classifier if the encoder is frozen.
- **Bias refitting** (`jesa.heads.refit_biases`): the biases are refitted on the original features.
- **Prediction**: encoder and linear classifier only, without any extra cost.

## Results

Linear classifiers on frozen features, mean over twelve datasets, three encoders and five seeds at imbalance ratio 100.
All losses are tuned. The lead is JESA minus the other loss in balanced accuracy, with a 95% t interval over the datasets.

| Loss | Balanced accuracy | Lead of JESA | Rarest third | Macro-F1 |
|---|---|---|---|---|
| Logit adjustment (LA) | 64.35 | +2.03 [1.17, 2.88] | 52.46 | 60.77 |
| Class-Balanced Softmax, tuned | 64.48 | +1.90 [1.05, 2.75] | 54.27 | 60.81 |
| IFA (from EIFA-KD) | 64.63 | +1.75 [0.88, 2.62] | 52.75 | 61.06 |
| MetaSAug, with ten extra images per class | 65.10 | +1.28 [0.79, 1.76] | **57.71** | 61.26 |
| ISDA | 65.36 | +1.02 [0.69, 1.36] | 53.84 | 61.63 |
| ICDA | 65.38 | +1.00 [0.66, 1.33] | 53.43 | 61.68 |
| LA on whitened features | 65.46 | +0.92 [0.60, 1.23] | 51.67 | 61.57 |
| RISDA | 66.00 | +0.38 [0.16, 0.59] | 55.84 | 62.11 |
| Pooling alone | 66.12 | +0.26 [0.14, 0.38] | 55.07 | 62.43 |
| **JESA** | **66.38** | | 55.73 | **62.49** |

Fine-tuning of every layer and training from scratch, balanced accuracy on the same datasets and seeds. All settings are fixed.

| Loss | Fine-tuned ResNet-18 and DINOv2-S | ResNet-32 from scratch |
|---|---|---|
| LA | 71.93 | 60.82 |
| ISDA | 72.44 | **61.78** |
| Pooling alone | 72.60 | 61.18 |
| **JESA** | **73.31** | 61.26 |

JESA is made for pretrained networks. After training from scratch, the features of the training images vary much less within
their classes than those of held-out images, and ISDA is better. After fine-tuning, a part of the lead comes from the bias
refitting of JESA ([docs/methods.md](docs/methods.md)).

## Install

Python 3.10 or later and PyTorch 2.4 or later.

```bash
pip install -e .            # torch, numpy, scipy, PyYAML: the loss and all experiments on stored features
pip install -e ".[data]"    # adds timm, safetensors, huggingface_hub, pyarrow and Pillow to extract the features
pip install -e ".[dev]"     # adds pytest and ruff; run the tests with `pytest`
```

## Use the loss

With mini-batches, for a network that ends in a linear classifier:

```python
from jesa import JESALoss

criterion = JESALoss(num_classes=100, strength=1.0)

for epoch in range(epochs):
    # features of the whole training set, without random augmentation
    criterion.update(train_features(model), train_labels)
    for images, labels in loader:
        features = model(images)
        loss = criterion(features, classifier.weight, classifier.bias, labels)
        ...

# optional: fit the biases on the features themselves
classifier.bias.data = criterion.biases(train_features(model), classifier.weight, classifier.bias, train_labels)
```

With fixed features, `jesa` fits the classifier to convergence:

```python
from jesa.heads import fit_head
from jesa.means import corrected_means
from jesa.penalties import residuals, with_covariance

centred, counts = residuals(features, labels, num_classes)      # features [N, d], labels [N]
covariance = centred.T @ centred / (len(labels) - num_classes)
shifted = centred + corrected_means(features, labels, num_classes)[labels]
log_prior = (counts / counts.sum()).log()

def margin(weight):
    return 0.5 * with_covariance(weight, covariance)[labels]

head = fit_head(shifted, labels, num_classes, l2=0.1 / len(labels), log_prior=log_prior, margin=margin)
predictions = head.scores(new_features).argmax(1)
```

`jesa.methods.semantic.Joint` also refits the biases, as in the paper.

The L2 weight assumes features that are centred and scaled to unit mean squared length, as in our experiments
(`jesa.data.Task.from_split`).

## Code layout

```
src/jesa/
├── means.py        the mean correction
├── penalties.py    the variance penalties: class-wise and pooled
├── losses.py       JESALoss for training with mini-batches
├── heads.py        linear classifiers fitted with L-BFGS
├── methods/        ours, logit adjustment, ISDA, MetaSAug, ICDA, RISDA, IFA and the ablations, with their tuning grids
├── data/           image pools, encoders, feature extraction and long-tailed splits
├── evaluation/     metrics, choice of settings, paired tests and tables
├── training/       fine-tuning of pretrained networks, and a ResNet-32 from scratch
├── experiments/    the experiments and their runner
└── cli/            the jesa-* commands
configs/            one configuration per experiment
docs/               data, methods and settings, reproduction
results/            result files, one per run
tests/              unit tests, and tests that recompute released results
```

## Reproduce the experiments

```bash
jesa-features all --data-root data --out features          # after the downloads in docs/data.md
jesa-run configs/main.yaml --features features --out results
jesa-tables results/main
```

`configs/` holds one file for each experiment: the main comparison, the same comparison with equal data, the ablation
study, joint estimation in competing losses, the correction strength and the two parts of the shift, other imbalance
ratios, fine-tuning, and a network trained from scratch. Runs that are already in `results/` are skipped. The protocol in short:

- twelve datasets with three frozen encoders, and the same five seeds everywhere;
- no official test set is read: training and held-out images come from the training and validation images;
- settings are chosen on one held-out half, and scores are reported on the other;
- every tuned method is tuned in the same way, and ours has the same grid as ISDA.

See [docs/data.md](docs/data.md) for the downloads and splits, [docs/methods.md](docs/methods.md) for the losses, their
settings and the metrics, and [docs/reproduce.md](docs/reproduce.md) for all commands.

## License

JESA is released under the Apache License 2.0 (`LICENSE`), Copyright 2027 M. Fazri Nizar. `NOTICE` credits the works
whose methods are reimplemented here. The datasets and the encoder weights remain under the terms of their providers.
