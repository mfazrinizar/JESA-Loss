# Data

The experiments use twelve public datasets. **No official test set is read.** Each dataset is a pool of its official
training images, plus the validation images where the dataset has them. `jesa` draws the training sets and the two
held-out halves from this pool.

| Name | Files under `data/` | Source | Images in the pool |
|---|---|---|---|
| `bloodmnist` | `bloodmnist_64.npz` | [MedMNIST+](https://zenodo.org/records/10519652) | training and validation |
| `organamnist` | `organamnist_64.npz` | [MedMNIST+](https://zenodo.org/records/10519652) | training and validation |
| `dermamnist` | `dermamnist_64.npz` | [MedMNIST+](https://zenodo.org/records/10519652) | training and validation |
| `pathmnist` | `pathmnist.npz` (28 pixels) | [MedMNIST+](https://zenodo.org/records/10519652) | training and validation |
| `tissuemnist` | `tissuemnist_64.npz` | [MedMNIST+](https://zenodo.org/records/10519652) | training and validation |
| `cifar100` | `cifar-100-python/train` | [CIFAR](https://www.cs.toronto.edu/~kriz/cifar.html), Python version | training |
| `resisc45` | `resisc45/train.parquet`, `resisc45/validation.parquet` | [timm/resisc45](https://huggingface.co/datasets/timm/resisc45) | training and validation |
| `food101` | `food101/train0.parquet` to `food101/train7.parquet` | [ethz/food101](https://huggingface.co/datasets/ethz/food101) | training |
| `eurosat` | `eurosat/train.parquet`, `eurosat/validation.parquet` | [timm/eurosat-rgb](https://huggingface.co/datasets/timm/eurosat-rgb) | training and validation |
| `svhn` | `svhn/train.parquet` | [ufldl-stanford/svhn](https://huggingface.co/datasets/ufldl-stanford/svhn), cropped digits | training |
| `galaxy10` | `galaxy10/train0.parquet` to `galaxy10/train4.parquet` | [matthieulel/galaxy10_decals](https://huggingface.co/datasets/matthieulel/galaxy10_decals) | training |
| `emnist_letters` | `emnist_letters/train.parquet` | [tanganke/emnist_letters](https://huggingface.co/datasets/tanganke/emnist_letters) | training |

## Download

```bash
mkdir -p data/resisc45 data/food101 data/eurosat data/svhn data/galaxy10 data/emnist_letters
hub=https://huggingface.co/datasets

for name in bloodmnist_64 organamnist_64 dermamnist_64 pathmnist tissuemnist_64; do
    curl -L -o data/$name.npz https://zenodo.org/records/10519652/files/$name.npz
done

curl -L https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz | tar -xz -C data

for part in train validation; do
    curl -L -o data/resisc45/$part.parquet \
        https://huggingface.co/datasets/timm/resisc45/resolve/main/data/$part-00000-of-00001.parquet
done

for i in 0 1 2 3 4 5 6 7; do
    curl -L -o data/food101/train$i.parquet \
        https://huggingface.co/datasets/ethz/food101/resolve/main/data/train-0000$i-of-00008.parquet
done

for part in train validation; do
    curl -L -o data/eurosat/$part.parquet $hub/timm/eurosat-rgb/resolve/main/data/$part-00000-of-00001.parquet
done

curl -L -o data/svhn/train.parquet \
    $hub/ufldl-stanford/svhn/resolve/main/cropped_digits/train-00000-of-00001.parquet
curl -L -o data/emnist_letters/train.parquet \
    $hub/tanganke/emnist_letters/resolve/main/emnist-letters/train-00000-of-00001.parquet

i=0
for hash in 3ac4e3b3fa8df68d 72e716d68bb13413 8dd97810f77d7a20 0e1eda89906f6ebb cbbd007c0641d389; do
    curl -L -o data/galaxy10/train$i.parquet \
        $hub/matthieulel/galaxy10_decals/resolve/main/data/train-0000$i-of-00005-$hash.parquet
    i=$((i + 1))
done
```

MD5 checksums of the files that we used:

```
2b94928a2ae4916078ca51e05b6b800b  bloodmnist_64.npz
2dcccc29b88e6da5a01161ef20cda288  organamnist_64.npz
b70a2f5635c6199aeaa28c31d7202e1f  dermamnist_64.npz
a8b06965200029087d5bd730944a56c1  pathmnist.npz
eb9058c3a382ffc7106e4002c42a8d85  cifar-100-python.tar.gz
288febd4a202a731c88cd70189f3483e  resisc45/train.parquet
fcff8601dc63d732f33eef79dca230eb  resisc45/validation.parquet
```

Food-101 needs about 3.8 GB. The datasets remain under the terms of their providers. Check them before you use the
data for another purpose. DermaMNIST, for example, is for non-commercial use only.

## Pools and splits

A pool holds at most 1,200 images per class (600 for Food-101 and EMNIST Letters). They are drawn with a fixed generator, so every
backbone sees the same images.

For a seed and an imbalance ratio, `jesa.data.long_tailed_split` does the following:

1. It draws a random order of the classes. The first class is the largest.
2. For each class, it sets images aside: 600 (datasets with at most ten classes, and OrganAMNIST), 200 (Food-101 and EMNIST Letters), 160 (RESISC45) or 100 (CIFAR-100), but at
   most a third of the class. One half of them is the *tuning* half, the other the *reporting* half.
3. It fills the training set from the remaining images. The class sizes fall exponentially from 400 to 400 divided by
   the ratio.

Settings are chosen on the tuning half. All reported scores come from the reporting half.

## Features

```bash
jesa-features all --data-root data --out features
```

This writes one file `features/<dataset>_<backbone>.npz` with the arrays `features` and `labels`.

| Name | Backbone | Weights | Input size |
|---|---|---|---|
| `dinov2_s` | DINOv2 ViT-S/14 | [facebook/dinov2-small](https://huggingface.co/facebook/dinov2-small) | 112, or 224 for RESISC45, Food-101 and Galaxy10 |
| `dinov2_b` | DINOv2 ViT-B/14 | [facebook/dinov2-base](https://huggingface.co/facebook/dinov2-base) | 112, or 224 for RESISC45, Food-101 and Galaxy10 |
| `deit_ti` | DeiT-Tiny/16 | [timm/deit_tiny_patch16_224.fb_in1k](https://huggingface.co/timm/deit_tiny_patch16_224.fb_in1k) | 224 |
| `resnet18` | ResNet-18 | [timm/resnet18.tv_in1k](https://huggingface.co/timm/resnet18.tv_in1k) | 224 |

To use your own features, write a file with the same two arrays, or build a `jesa.data.Task` directly.
