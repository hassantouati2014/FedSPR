#!/usr/bin/env bash
# Runs the methods on the six settings (CIFAR-10/100 x LeNet-5/VGG-11/ResNet-18),
# one run after another.
#   bash run_experiments.sh                       # all methods, 1000 rounds
#   bash run_experiments.sh standard serverdata   # only FedBCGD and FedSPR
#   ROUNDS=200 SEED=0 bash run_experiments.sh fedavg
# Results: results/<dataset>_<model>/<method>_seed<SEED>.{csv,json,log}.
# Runs checkpoint every 50 rounds; running the script again resumes an
# unfinished run and skips finished ones.
set -u
cd "$(dirname "$0")"
SEED=${SEED:-44}
ROUNDS=${ROUNDS:-1000}
METHODS=("$@")
[ ${#METHODS[@]} -eq 0 ] && METHODS=(standard serverdata fedavg fedadam_block)

# dataset model client_lr fedadam_server_lr
while read -r DATASET MODEL LR SLR; do
  DIR=results/${DATASET}_${MODEL}
  mkdir -p "$DIR"
  for METHOD in "${METHODS[@]}"; do
    if [ -e "$DIR/${METHOD}_seed${SEED}.json" ]; then
      echo "skip ${DATASET}_${MODEL} $METHOD (finished)"
      continue
    fi
    echo "run ${DATASET}_${MODEL} $METHOD $(date '+%F %T')"
    python -u fedbcgd.py \
      --method "$METHOD" --dataset "$DATASET" --model "$MODEL" \
      --seed "$SEED" --rounds "$ROUNDS" \
      --num_clients 100 --selection 0.5 --alpha 0.6 \
      --E 5 --batch_size 50 --samples_per_client 500 \
      --lr "$LR" --lr_decay 0.998 --weight_decay 0.001 \
      --num_blocks 10 --proxy_fraction 0.05 --server_steps 10 \
      --server_lr "$SLR" \
      --ckpt_every 50 --out_dir "$DIR" >> "$DIR/${METHOD}_seed${SEED}.log" 2>&1
  done
done <<'EOF'
cifar10 lenet5 0.1 0.03
cifar10 vgg11 0.05 0.01
cifar10 resnet18 0.05 0.01
cifar100 lenet5 0.1 0.03
cifar100 vgg11 0.05 0.01
cifar100 resnet18 0.05 0.01
EOF
echo "all done $(date '+%F %T')"
