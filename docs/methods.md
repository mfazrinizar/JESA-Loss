# Methods and settings

All losses train a linear classifier on frozen features. All use logit adjustment, except one option of RISDA (below). L-BFGS fits them to convergence.
`c` is the augmentation strength. L2 weights are in units of `1 / N`, with `N` the number of training images. Every loss
with a variance penalty is tuned over the same L2 weights: 0.01, 0.03, 0.1 and 0.3.

| Name in the configs | Loss | Tuned settings |
|---|---|---|
| `joint` | JESA (ours), tuned | `c` and L2 |
| `joint_fixed` | JESA (ours), `c = 1`, L2 `0.1` | none |
| `la` | logit adjustment | L2 |
| `cbs` | Class-Balanced Softmax: logit adjustment with a tuned strength of the prior | `beta` and L2 |
| `la_whitened` | logit adjustment on whitened features | ridge and L2 |
| `isda`, `isda_fixed` | ISDA with class-wise covariances | `c` and L2 (same grid as JESA), or none |
| `metasaug` | MetaSAug | `c`, step size and L2 |
| `icda` | ICDA, direct quantification | `c` and L2 |
| `risda` | RISDA | version, confusion matrix, `alpha`, `beta`, weights, L2 |
| `ifa` | IFA, the implicit feature augmentation of EIFA-KD | `alpha`, support classes, borrowed classes, strength, L2 |
| `pooled`, `pooled_fixed` | pooling alone: the pooled covariance with the training means | `c` and L2, or none |
| `identity`, `diagonal` | an identity or diagonal matrix in place of the pooled covariance, with the training means | `c` and L2 |
| `la_means`, `isda_means` | logit adjustment and ISDA with mean correction | as without the correction |
| `separate_means` | JESA, but every class mean is shrunk separately | `c` and L2 |
| `joint_full` | JESA with full instead of half correction | `c` and L2 |
| `joint_shifted_biases` | JESA without bias refitting | `c` and L2 |
| `metasaug_joint`, `icda_joint`, `risda_joint` | the competing loss with joint estimation: pooled covariance, mean correction and bias refitting | as the competing loss |
| `metasaug_pooled`, `icda_pooled`, `risda_pooled` | the competing loss with pooling alone | as the competing loss |

The grids are in the `grid` method of each class in `src/jesa/methods/`. RISDA, ICDA, MetaSAug and IFA have more
hyperparameters of their own, so these are first tuned at L2 `0.1`, and `refine` then tries the other L2 weights. For data with
more than 20 classes, some grids have fewer settings. The number of settings tried is stored with every result.

## Mean correction

`src/jesa/means.py` contains the mean correction. Its constants are the same for every dataset and encoder.

1. The means of all training images, weighted by the square roots of the class sizes, give the contrasts between the
   classes.
2. The training images of every class are split at random into two halves. The pooled covariance of one half, with a ridge
   of 0.1 times the mean variance, defines whitened coordinates, sorted by eigenvalue. The pooled covariance of the other
   half gives the noise variance along them.
3. The coordinates are divided into four bands that end at `d/24`, `d/6`, `d/2` and `d`. In every band, matrix James–Stein
   shrinkage reduces the directions of the class space whose energy is close to the expected noise energy.
4. The corrected contrasts are averaged over both orders of the halves and 8 random splits.
5. JESA moves every class mean by half of this correction. The biases are refitted on the original features.

## Implementation of the published losses

RISDA, ICDA, MetaSAug and EIFA-KD were proposed for whole networks. We adapt their losses to a linear
classifier on frozen features. They are our own implementations and not the authors' pipelines. The comparison covers
losses for a classifier that need no further network.

- **Ramps.** ISDA and its extensions increase the augmentation strength during training. We train the classifiers to
  convergence, so it has its final value from the start.
- **RISDA.** The paper and the [released code](https://github.com/xiaohua-chen/RISDA) borrow covariances in different
  ways, so the grid contains three versions. `paper` follows Equations 2 to 7: a tail class adds the covariances of the
  classes that it is confused with to its own. `single` is one step of the released code: a tail class takes the weighted
  mean of all class covariances, itself included. The released code writes this mean back after every batch, and
  `repeated` approximates the limit of many such steps with a constant update fraction. The confusion matrix comes from
  a cross-entropy classifier. We use its predictions on the training images as in the original, or five-fold
  predictions, and let the tuning half choose. The released code applies the shift `alpha` to the features and again to
  the logits, so its `alpha` is half of ours. The original class-balanced weights, which replace logit adjustment, are
  also in the grid.
- **ICDA.** The borrowing weights depend on the classifier. We alternate three times between weights and classifier.
- **MetaSAug.** The covariances are updated with 8 meta-gradient steps (3 for data with more than 20 classes), and the
  classifier is refitted after each step. The original evaluates the loss on the extra images after a virtual step of the
  classifier. Our classifier has converged, so this step is almost zero and we evaluate in place. The corrected
  covariances carry over from step to step and are kept positive semidefinite. The extra images are ten labelled images
  per class from the tuning half. No other method receives them in `configs/main.yaml`; `configs/equal_data.yaml` gives them to all.
- **Class-Balanced Softmax.** The loss adds `beta` times the log prior to the logits. Our biases have no L2 penalty, so at
  convergence `beta` changes only the biases.
- **IFA.** EIFA-KD trains three branches of a network. We use its implicit loss for the classifier (Equations 12 and 13)
  and leave out the synthesised features and the distillation. The results therefore say nothing about EIFA-KD as a
  whole. The paper does not state the number of support classes or of borrowed classes, so both are tuned. Support
  classes are those most often predicted by mistake. We count the three highest wrong classes of every misclassified
  image in five-fold predictions of a classifier with logit adjustment, and break ties at random. The grid has the
  published strength (0.7) with the published class strengths, for both published values of `alpha`. Our features have
  another scale, so it also has seven strengths for class strengths with mean one. As for ICDA, we alternate three times
  between the borrowed classes and the classifier.

## Equal data

`configs/equal_data.yaml` gives the ten extra images per class to every method. MetaSAug uses them in its meta step, and
all other methods add them to the training set, so counts, prior, means and covariances include them. Every method is
then tuned on the rest of the tuning half. Features are centred and scaled with the enlarged training set. The reporting
half is the same as in the main comparison, and the metrics use the class frequencies of the original training set.
Every result stores the size of the smallest class in the reduced tuning half.

## The correction strength and the parts of the shift

`configs/correction.yaml` fits the loss with fixed settings and 0, 25, 50, 75 and 100% of the correction. The means of
all held-out images stand in for the true class means. For the rarest third of the classes, it stores the squared
whitened distance from the nearest other class with the training means, the corrected means and the true means, and the
error of the means.

`configs/shift_parts.yaml` divides the shift into removed noise and lost class differences. Here the means of the tuning
half stand in for the true class means, because accuracy is measured on the reporting half. For fixed training images the
correction is a linear map, so the shift is exactly the sum of these two parts. Each part is then applied alone.

## Fine-tuning

`configs/fine_tuning.yaml` and `configs/fine_tuning_many.yaml` fine-tune every layer of a pretrained ResNet-18 and DINOv2-S
together with the classifier, on images of 112 x 112 pixels. The optimizer is AdamW with a one-cycle schedule, batches of
64 images and 20 epochs (10 for data with 26 or more classes). The learning rate of the pretrained layers is `3e-4` for the ResNet-18
and `1e-5` for DINOv2-S, chosen with logit adjustment on other seeds. The classifier starts from its fit on the frozen
features. The covariances and the class shifts are recomputed after every epoch. Images of digits and letters are not
mirrored. All losses use `c = 1`. Every result holds three scores:

- `trained`: each loss as it is defined. JESA ends with bias refitting on the original features. The other losses have no
  class shifts and keep their trained biases.
- `fitted_biases`: every loss ends with bias refitting.
- `refitted`: the whole classifier is refitted on the final features.

## Training from scratch

`configs/from_scratch.yaml` trains a ResNet-32 on images of 32 x 32 pixels with the recipe of ISDA: running class
covariances from the features of the mini-batches, and an augmentation strength that increases linearly to 0.5. JESA uses the same
estimates and pools them. Once per epoch, it corrects the class means from the latest feature of every training image,
and the class shifts increase in the same way. The network fits its training images almost perfectly, so the biases
are not refitted. The gradient norm is clipped at 5 for all losses, because the penalty is quadratic in the weights and
training diverged without clipping in rare cases. Nothing is tuned.

## Metrics

- **Balanced accuracy** is the mean recall over the classes.
- **Rarest third** is the mean recall over the third of the classes with the fewest training images.
- **Macro-F1** is computed for a test set with the class frequencies of the training set. The held-out halves are
  balanced, so the confusion matrix is reweighted. The best decision for macro-F1 is not the best one for balanced
  accuracy. Every method therefore receives one offset `delta * log(prior)`, chosen on the tuning half.

Tests compare the means of the datasets, each one averaged over seeds and encoders. `jesa-tables` reports exact
two-sided sign-flip tests, Holm-adjusted, and 95% t intervals.
