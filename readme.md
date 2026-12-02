# COVER

**Cross-Evaluated Value-Boundary Planning with Learned World Models**

Yao-Hui Li, Xin Li, Boya Zhang, and Wei Pang

Accepted at **AAAI 2027**.

This repository contains the official implementation of COVER, built on TD-MPC2.

## Installation

We recommend using the environment provided by TD-MPC2:

```bash
conda env create -f environment.yaml
conda activate tdmpc2
```

For ManiSkill2 tasks, download the required assets:

```bash
python -m mani_skill2.utils.download_asset all
export MS2_ASSET_DIR=/path/to/maniskill2/data
```

## Training

Run the following command from the project directory:

```bash
task=dog-run
exp_name=COVER
steps=4000000

mkdir -p console_log/${exp_name}

seed=1
CUDA_VISIBLE_DEVICES=0 nohup python train.py \
    task=${task} \
    steps=${steps} \
    exp_name=${exp_name} \
    seed=${seed} \
    > console_log/${exp_name}/${task}_${seed}.log 2>&1 &
```
