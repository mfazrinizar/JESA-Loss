# Reproducing the experiments

```bash
pip install -e ".[data]"
jesa-features all --data-root data --out features      # docs/data.md lists the downloads
```

Every experiment is one configuration, and every number is an average over the same five seeds (600 to 604).

| Configuration | Content | Runs |
|---|---|---|
| `configs/main.yaml` | comparison with published losses at ratio 100 | 180 |
| `configs/equal_data.yaml` | the same comparison when every method receives the extra images of MetaSAug | 180 |
| `configs/ablation.yaml` | parts of the loss and other covariances | 180 |
| `configs/correction.yaml` | strength of the correction: distances, errors and accuracy | 180 |
| `configs/shift_parts.yaml` | removed noise and lost class differences, each one alone | 180 |
| `configs/plug_in_joint.yaml` | the joint estimates inside RISDA, ICDA and MetaSAug | 180 |
| `configs/plug_in_pooled.yaml` | the pooled covariance inside RISDA, ICDA and MetaSAug | 180 |
| `configs/ratios.yaml` | imbalance ratios 10, 50 and 200 | 540 |
| `configs/pretrained_resnet.yaml` | frozen features of a ResNet-18 pretrained on ImageNet | 60 |
| `configs/fine_tuning.yaml` | training every layer of a pretrained network, eight datasets | 80 |
| `configs/fine_tuning_many.yaml` | the same for the four datasets with many classes | 40 |
| `configs/from_scratch.yaml` | a ResNet-32 trained from scratch | 60 |

```bash
jesa-run configs/main.yaml --features features --out results
jesa-tables results/main
jesa-tables results/main --reference joint_fixed
jesa-tables results/equal_data
jesa-tables results/main results/ablation --methods pooled la_means isda_means separate_means joint_full
jesa-tables results/correction --reference strength_0.5
jesa-tables results/shift_parts --reference none_0
jesa-tables results/main results/plug_in_joint --reference risda_joint --methods risda
jesa-tables results/pretrained_resnet
jesa-run configs/fine_tuning.yaml --data-root data --out results
jesa-run configs/fine_tuning_many.yaml --data-root data --out results
jesa-tables results/fine_tuning results/fine_tuning_many --reference joint_fixed \
    --metrics trained.balanced_accuracy fitted_biases.balanced_accuracy refitted.balanced_accuracy
jesa-run configs/from_scratch.yaml --data-root data --out results
jesa-tables results/from_scratch --reference joint_fixed
```

A run is one dataset, backbone, seed and level. It writes one file to `results/<experiment>/`. Finished methods are
skipped, so you can stop at any time and start the same command again. `--datasets`, `--backbones` and `--seeds`
select a part.

## Resources

One GPU with 6 GB is enough (we used an RTX 2060 and Tesla T4). A run of the main comparison takes a few minutes there.
Everything with frozen features also runs on a CPU with `--device cpu`.

## Numerical reproducibility

Splits, folds and extra images depend only on the seed. The classifiers solve their problems in single precision, and
rounding differs between devices and library versions. With only few held-out images per class, as for DermaMNIST, one
changed decision can move the balanced accuracy of a single run by up to a point. Averages over datasets move by a few
hundredths. Training a network also depends on the random generator of the GPU.

## Tests

```bash
pip install -e ".[dev]"
pytest                                    # unit tests, no data needed
JESA_FEATURES=features pytest -m equivalence    # recomputes three runs of results/main
```
