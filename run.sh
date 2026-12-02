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