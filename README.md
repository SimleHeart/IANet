# IANet for Person Re-Identification

PyTorch implementation of the spatial and channel interaction-and-aggregation
blocks from **Interaction-and-Aggregation Network for Person Re-Identification**
(CVPR 2019).

## Setup

Tested with Python 3.10, PyTorch 2.5.1, torchvision 0.20.1 and CUDA 12.1.
Run the commands below from the repository root.

```bash
python -m pip install -r requirements.txt
```

Get the datasets from [Market-1501](https://zheng-lab-anu.github.io/Project/project_reid.html)
and [MSMT17](https://www.pkuvmc.com/dataset/dataset.html). The dataset root is
the extracted directory for each command. Market-1501 uses
`bounding_box_train/`, `query/`, and `bounding_box_test/`.
MSMT17 accepts either that flat layout with MSMT17 filenames or the original V1
layout with `train/`, `test/`, and `list_{train,query,gallery}.txt`.
The reported MSMT17 runs used the flat layout with 32,621 training, 11,659
query, and 82,161 gallery images. Dataset files are distributed separately.

## Train on a single GPU

```bash
# Market-1501
python main.py --cfg configs/res50_ce_triplet.yaml --root datasets/Market-1501-v15.09.15 --gpu 0
python main.py --cfg configs/ianet_market1501.yaml --root datasets/Market-1501-v15.09.15 --gpu 0

# MSMT17
python main.py --cfg configs/res50_msmt17.yaml --root datasets/MSMT17 --gpu 0
python main.py --cfg configs/ianet_msmt17.yaml --root datasets/MSMT17 --gpu 0
```

Training starts from torchvision's ResNet-50 ImageNet V1 weights.
The defaults are 60 epochs, batch size 64 with 4 images per identity group,
Adam at 0.00035 with weight decay 0.0005, and a tenfold LR drop after epochs
20 and 40. Evaluation runs every five epochs. Logs and checkpoints are written
to `runs/<dataset>/<tag>/`. Pass `--output` to use a different root directory.

## Download pretrained checkpoints

These single-GPU IANet checkpoints are from epoch 60.

| Dataset | Download |
|---|---|
| Market-1501 | [IANet epoch-60 checkpoint](https://github.com/SimleHeart/IANet/releases/download/v1.0.0/ianet-market1501-epoch60.pth.tar) |
| MSMT17 | [IANet epoch-60 checkpoint](https://github.com/SimleHeart/IANet/releases/download/v1.0.0/ianet-msmt17-epoch60.pth.tar) |

[SHA-256 checksums](https://github.com/SimleHeart/IANet/releases/download/v1.0.0/SHA256SUMS)

## Evaluate a checkpoint

Use the same config and dataset root used for training. If you downloaded a
released checkpoint, pass the downloaded file path to `--resume`.

```bash
python main.py --cfg configs/ianet_msmt17.yaml --root datasets/MSMT17 --gpu 0 \
  --eval --resume runs/msmt17/ianet-ce-triplet-single/checkpoint_ep60.pth.tar
```

Use `checkpoint_ep60.pth.tar` to evaluate the final epoch. The trainer
also records the checkpoint with the highest evaluated Rank-1 as
`best_model.pth.tar`.

## Citation

```makefile
@InProceedings{CVPR2019IANet
author = {Hou, Ruibing and Ma, Bingpeng and Chang, Hong and Gu, Xinqian and Shan, Shiguang and Chen, Xilin},
title = {Interaction-And-Aggregation Network for Person Re-Identification},
booktitle = {CVPR},
year = {2019}
}
```
