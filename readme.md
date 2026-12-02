# COVER

**Cross-Evaluated Value-Boundary Planning with Learned World Models**

Yao-Hui Li, Xin Li, Boya Zhang, and Wei Pang

Accepted at **AAAI 2027**.

This repository contains the official implementation of COVER, built on TD-MPC2.

## Abstract

Model-based reinforcement learning (MBRL) combines predictions from learned world models with value estimates to select candidate action sequences through lookahead planning.
However, repeatedly selecting and weighting high-scoring trajectories can amplify positive estimation errors, allowing spuriously optimistic candidates to steer subsequent planning iterations and degrade action selection.
We identify and formalize this effect as **planning-induced optimism**, defined by positive expected estimation error among planner-weighted elites, and show that top-*k* selection can induce the bias from zero-mean candidate errors while MPPI weighting further amplifies it.
To mitigate this bias, we propose **COVER** (Cross-Evaluated Value-Boundary Planning), which separates elite selection from weighting through disjoint value-head committees.
COVER further calibrates head-wise elite support against replay-based return targets to softly attenuate candidates associated with optimistic residuals.
Experiments on simulated benchmarks demonstrate improved sample efficiency and final performance over strong baselines.
Real-robot manipulation experiments further show that COVER matches or exceeds the best baseline success rate while requiring the fewest human-in-the-loop interventions.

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
