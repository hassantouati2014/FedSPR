# FedBCGD and FedSPR

Federated learning on CIFAR-10 and CIFAR-100 with block-wise uploads. Each client uploads only one block of the model plus a small shared head, instead of the full model.

Everything is in one script, `fedbcgd.py`: data loading and partitioning, the three models and the four methods.

## Methods

| Method | `--method` | What the client uploads | Server update |
|---|---|---|---|
| FedBCGD | `standard` | its assigned block + shared head | average each block over the clients that sent it |
| FedSPR | `serverdata` | its assigned block + shared head | as FedBCGD, then 10 SGD steps on a small proxy set the server owns |
| FedAvg | `fedavg` | full model update | average of the updates |
| FedAdam | `fedadam_block` | its assigned block + shared head | block-wise average applied by an Adam server optimizer |

`--method fedadam` is FedAdam with full-model uploads.

In every method, each selected client trains the full model locally for `E` epochs. The methods differ only in what is uploaded and how the server merges it.

## Models

| `--model` | Architecture | Shared head |
|---|---|---|
| `lenet5` | 2 conv layers (64 channels) + 3 fully connected layers | `fc2`, `fc3` |
| `vgg11` | 8 conv layers (no BatchNorm) + classifier 512→256→classes | classifier |
| `resnet18` | CIFAR ResNet-18 (3×3 stem), GroupNorm(2) instead of BatchNorm | final linear layer |

With `--num_blocks 10` (the default), the parameters outside the head are split layer by layer into 10 blocks. A model with fewer than 10 such layers gets some empty blocks: LeNet-5 has 3 layers, so 7 of its blocks are empty, and VGG-11 has 8 conv layers, so 2 are empty. A client assigned an empty block uploads only the shared head.

## Data

`--dataset cifar10` or `cifar100`, downloaded to `data/` on the first run.

- 5% of the training set (2,500 images) is the server's proxy set. It is removed from every client's data, and only FedSPR trains on it.
- The rest is split over 100 clients with 500 samples each. Each client's label mix is drawn from a Dirichlet distribution, Dir(`alpha`), with `alpha` = 0.6.
- Training uses random crop and horizontal flip.

All methods use the same partition and proxy set for a given seed.

## Usage

```bash
pip install -r requirements.txt

# one run
python fedbcgd.py --method serverdata --dataset cifar10 --model resnet18 --rounds 1000

# every method on the six settings (CIFAR-10/100 x LeNet-5/VGG-11/ResNet-18)
bash run_experiments.sh
bash run_experiments.sh standard serverdata   # only some methods
```

Defaults:

- 100 clients, 50 selected per round
- 5 local epochs, batch size 50
- client learning rate 0.1 for LeNet-5 and 0.05 for the others, multiplied by 0.998 each round
- weight decay 0.001
- FedSPR: 10 server SGD steps per round, batch size 50, at the client learning rate
- FedAdam: server learning rate 0.03 for LeNet-5 and 0.01 for the others, as set in `run_experiments.sh`

Each run writes `<out_dir>/<method>_seed<seed>.csv` (test accuracy and loss every 10 rounds) and a `.json` summary.

With `--ckpt_every N`, a run saves a checkpoint every N rounds. Running the same command again resumes from that checkpoint.

## Communication rounds (float)

To compare methods by communication, count one float round as one full-model upload per client. A block method's round r then corresponds to (r + 1) × upload fraction float rounds, where the upload fraction is the average of (block + head) / model size:

| | LeNet-5 | VGG-11 | ResNet-18 |
|---|---|---|---|
| CIFAR-10 | 0.186 | 0.113 | 0.100 |
| CIFAR-100 | 0.203 | 0.115 | 0.104 |
