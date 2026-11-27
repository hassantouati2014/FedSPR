"""Federated learning on CIFAR-10/100 with block-wise uploads.

Methods, selected with --method:

  standard       FedBCGD. Each selected client trains the full model locally
                 and uploads only (its assigned block) + (the shared head).
                 The server averages each block over the clients that sent it.
  serverdata     FedSPR. FedBCGD, plus after every aggregation the server runs
                 a few SGD steps on a small labelled proxy set it owns.
  fedavg         FedAvg. Each selected client uploads its full model update;
                 the server averages them.
  fedadam_block  FedAdam with the FedBCGD upload: each block is averaged over
                 its senders and the result is applied by an Adam server
                 optimizer.
  fedadam        FedAdam with full-model uploads.

Models (--model): lenet5, vgg11, resnet18.
Datasets (--dataset): cifar10, cifar100 (downloaded to --data_dir).

All methods use the same client data partition and reserve the same proxy set
(removed from every client's data); only serverdata trains on it.
Results go to <out_dir>/<method>_seed<seed>.{csv,json}.
"""
import argparse
import csv
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets

METHODS = ['standard', 'serverdata', 'fedavg', 'fedadam_block', 'fedadam']
FULL_UPLOAD = {'fedavg', 'fedadam'}          # every other method uploads block + head
ADAM_SERVER = {'fedadam', 'fedadam_block'}

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('--method', choices=METHODS, required=True)
p.add_argument('--dataset', choices=['cifar10', 'cifar100'], default='cifar100')
p.add_argument('--model', choices=['lenet5', 'vgg11', 'resnet18'], default='resnet18')
p.add_argument('--seed', type=int, default=44)
p.add_argument('--rounds', type=int, default=1000)
p.add_argument('--num_clients', type=int, default=100)
p.add_argument('--selection', type=float, default=0.5, help='fraction of clients per round')
p.add_argument('--alpha', type=float, default=0.6, help='Dirichlet concentration (non-IID level)')
p.add_argument('--E', type=int, default=5, help='local epochs')
p.add_argument('--batch_size', type=int, default=50)
p.add_argument('--lr', type=float, default=None, help='client lr (default 0.1 lenet5, 0.05 others)')
p.add_argument('--lr_decay', type=float, default=0.998, help='per-round lr decay')
p.add_argument('--weight_decay', type=float, default=1e-3)
p.add_argument('--samples_per_client', type=int, default=500)
p.add_argument('--proxy_fraction', type=float, default=0.05,
               help='fraction of the train set owned by the server (excluded from clients)')
p.add_argument('--server_steps', type=int, default=10, help='server SGD steps per round (serverdata)')
p.add_argument('--server_batch', type=int, default=50)
p.add_argument('--server_lr_scale', type=float, default=1.0,
               help='serverdata: server lr = scale * current client lr')
p.add_argument('--server_lr', type=float, default=0.01, help='FedAdam server learning rate')
p.add_argument('--server_tau', type=float, default=0.01, help='FedAdam Adam epsilon')
p.add_argument('--num_blocks', type=int, choices=[5, 10], default=10,
               help='blocks besides the shared head (10: layer-wise, see ten_parameter_blocks)')
p.add_argument('--eval_every', type=int, default=10)
p.add_argument('--ckpt_every', type=int, default=0,
               help='save <tag>.ckpt.pt every N rounds and resume from it if present (0: off)')
p.add_argument('--data_dir', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data'))
p.add_argument('--out_dir', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results'))
p.add_argument('--tag', default='')
args = p.parse_args()

dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
NUM_CLASSES = 10 if args.dataset == 'cifar10' else 100
if args.lr is None:
    args.lr = 0.1 if args.model == 'lenet5' else 0.05

# ----------------------------------------------------------------- data ----
MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
STD = torch.tensor([0.2023, 0.1994, 0.2010]).view(1, 3, 1, 1)


def load(train):
    """The whole CIFAR split as normalized tensors on the device."""
    dataset_class = datasets.CIFAR10 if args.dataset == 'cifar10' else datasets.CIFAR100
    ds = dataset_class(args.data_dir, train=train, download=True)
    x = torch.from_numpy(ds.data).permute(0, 3, 1, 2).float().div(255)
    x = ((x - MEAN) / STD).to(dev)
    return x, torch.tensor(ds.targets).to(dev)


def augment(x, gen):
    """Random crop (pad 4) + horizontal flip, per sample, on the GPU."""
    b = x.shape[0]
    xp = F.pad(x, (4, 4, 4, 4))
    i = torch.randint(0, 9, (b,), device=dev, generator=gen)
    j = torch.randint(0, 9, (b,), device=dev, generator=gen)
    ar = torch.arange(32, device=dev)
    rows = (i[:, None] + ar)[:, None, :, None]
    cols = (j[:, None] + ar)[:, None, None, :]
    out = xp[torch.arange(b, device=dev)[:, None, None, None],
             torch.arange(3, device=dev)[None, :, None, None], rows, cols]
    flip = torch.rand(b, device=dev, generator=gen) < 0.5
    return torch.where(flip[:, None, None, None], out.flip(3), out)


def dirichlet_partition(labels, pool, rng):
    """Each client draws its label mix from Dir(alpha) and takes samples from the pool."""
    by_cls = [[] for _ in range(NUM_CLASSES)]
    for idx in pool:
        by_cls[labels[idx]].append(idx)
    for lst in by_cls:
        rng.shuffle(lst)
    ptr = np.zeros(NUM_CLASSES, dtype=int)
    mix = rng.dirichlet([args.alpha] * NUM_CLASSES, size=args.num_clients)
    parts = []
    for j in range(args.num_clients):
        cls = rng.choice(NUM_CLASSES, size=args.samples_per_client, p=mix[j])
        idxs = []
        for c in cls:
            if ptr[c] >= len(by_cls[c]):
                rng.shuffle(by_cls[c])
                ptr[c] = 0
            idxs.append(by_cls[c][ptr[c]])
            ptr[c] += 1
        parts.append(torch.tensor(idxs, device=dev))
    return parts


# --------------------------------------------------------------- models ----
class LeNet5(nn.Module):
    def __init__(self, n=NUM_CLASSES):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 5)
        self.conv2 = nn.Conv2d(64, 64, 5)
        self.fc1 = nn.Linear(64 * 5 * 5, 384)
        self.fc2 = nn.Linear(384, 192)
        self.fc3 = nn.Linear(192, n)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = F.relu(self.fc1(x.flatten(1)))
        return self.fc3(F.relu(self.fc2(x)))


class ResNetBasicBlock(nn.Module):
    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride, 1, bias=False)
        self.bn1 = nn.GroupNorm(2, planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, 1, 1, bias=False)
        self.bn2 = nn.GroupNorm(2, planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes, 1, stride, bias=False),
                nn.GroupNorm(2, planes),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))


class ResNet18(nn.Module):
    """CIFAR ResNet-18 (3x3 stem, no max-pool), GroupNorm instead of BatchNorm."""

    def __init__(self, n=NUM_CLASSES):
        super().__init__()
        self.in_planes = 64
        self.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        self.bn1 = nn.GroupNorm(2, 64)
        self.layer1 = self._make_layer(64, 2, 1)
        self.layer2 = self._make_layer(128, 2, 2)
        self.layer3 = self._make_layer(256, 2, 2)
        self.layer4 = self._make_layer(512, 2, 2)
        self.linear = nn.Linear(512, n)

    def _make_layer(self, planes, blocks, stride):
        layers = []
        for block_stride in [stride] + [1] * (blocks - 1):
            layers.append(ResNetBasicBlock(self.in_planes, planes, block_stride))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.linear(x)


class VGG11(nn.Module):
    """VGG-11 conv stack (8 convs, no BatchNorm), classifier 512 -> 256 -> n."""

    def __init__(self, n=NUM_CLASSES):
        super().__init__()
        channels = [3, 64, 128, 256, 512, 512]
        convs_per_stage = [1, 1, 2, 2, 2]
        for stage, (in_channels, out_channels, conv_count) in enumerate(
            zip(channels, channels[1:], convs_per_stage), start=1
        ):
            layers = []
            for layer_idx in range(conv_count):
                layers.extend([
                    nn.Conv2d(in_channels if layer_idx == 0 else out_channels,
                              out_channels, kernel_size=3, padding=1),
                    nn.ReLU(inplace=True),
                ])
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            setattr(self, f'features{stage}', nn.Sequential(*layers))
        self.classifier = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, n),
        )

    def forward(self, x):
        for stage in range(1, 6):
            x = getattr(self, f'features{stage}')(x)
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.classifier(x)


MODELS = {'lenet5': LeNet5, 'vgg11': VGG11, 'resnet18': ResNet18}


# ------------------------------------------------------- parameter blocks ----
def model_parameter_blocks(model):
    """(blocks, shared): parameter names per block, and the shared head that
    every client uploads in addition to its assigned block."""
    names = [name for name, _ in model.named_parameters()]
    if args.num_blocks == 10:
        return ten_parameter_blocks(names)
    if args.model == 'lenet5':
        blocks = [['conv1.weight', 'conv1.bias'],
                  ['conv2.weight', 'conv2.bias'],
                  ['fc1.weight', 'fc1.bias'],
                  [],
                  []]
        shared = ['fc2.weight', 'fc2.bias', 'fc3.weight', 'fc3.bias']
    elif args.model == 'vgg11':
        blocks = [[name for name in names if name.startswith(f'features{stage}.')]
                  for stage in range(1, 6)]
        shared = [name for name in names if name.startswith('classifier.')]
    else:
        prefixes = [('conv1.', 'bn1.', 'layer1.'), ('layer2.',), ('layer3.',),
                    ('layer4.0.',), ('layer4.1.',)]
        blocks = [[name for name in names if name.startswith(group)] for group in prefixes]
        shared = [name for name in names if name.startswith('linear.')]
    return checked_blocks(names, blocks, shared)


def ten_parameter_blocks(names):
    """10 blocks + the same shared head as the 5-block split. Models with
    fewer than 10 layers outside the head get layer-wise blocks plus empty ones."""
    def layer(*prefixes):
        return [name for name in names if name.startswith(prefixes)]

    if args.model == 'lenet5':
        blocks = [layer('conv1.'), layer('conv2.'), layer('fc1.')]
        shared = layer('fc2.', 'fc3.')
    elif args.model == 'vgg11':
        convs = sorted({name.rsplit('.', 1)[0] for name in names if name.startswith('features')},
                       key=lambda m: tuple(int(x) for x in m[len('features'):].split('.')))
        blocks = [layer(conv + '.') for conv in convs]
        shared = layer('classifier.')
    else:
        blocks = [layer('conv1.', 'bn1.', 'layer1.0.'), layer('layer1.1.'),
                  layer('layer2.0.'), layer('layer2.1.'), layer('layer3.0.'), layer('layer3.1.'),
                  layer('layer4.0.conv1.', 'layer4.0.bn1.', 'layer4.0.shortcut.'),
                  layer('layer4.0.conv2.', 'layer4.0.bn2.'),
                  layer('layer4.1.conv1.', 'layer4.1.bn1.'),
                  layer('layer4.1.conv2.', 'layer4.1.bn2.')]
        shared = layer('linear.')
    blocks += [[] for _ in range(10 - len(blocks))]
    return checked_blocks(names, blocks, shared)


def checked_blocks(names, blocks, shared):
    assigned = [name for block in blocks for name in block] + shared
    if len(assigned) != len(names) or set(assigned) != set(names):
        raise ValueError('Model parameter blocks must assign every parameter exactly once')
    return blocks, shared


# ---------------------------------------------------------------- train ----
@torch.no_grad()
def evaluate(model, x, y):
    model.eval()
    correct, loss = 0, 0.0
    for s in range(0, len(x), 1000):
        out = model(x[s:s + 1000])
        correct += (out.argmax(1) == y[s:s + 1000]).sum().item()
        loss += F.cross_entropy(out, y[s:s + 1000], reduction='sum').item()
    return 100.0 * correct / len(x), loss / len(x)


def server_sgd_steps(model, x, y, steps, lr, gen, idx_pool):
    """FedSPR: `steps` minibatch SGD steps on the server's proxy set."""
    opt = torch.optim.SGD(model.parameters(), lr=lr, weight_decay=args.weight_decay)
    model.train()
    for _ in range(steps):
        b = idx_pool[torch.randint(0, len(idx_pool), (args.server_batch,), device=dev, generator=gen)]
        opt.zero_grad()
        F.cross_entropy(model(augment(x[b], gen)), y[b]).backward()
        opt.step()


def main():
    tag = args.tag or f'{args.method}_seed{args.seed}'
    os.makedirs(args.out_dir, exist_ok=True)
    csv_path = os.path.join(args.out_dir, f'{tag}.csv')

    xtr, ytr = load(True)
    xte, yte = load(False)
    labels = ytr.cpu().numpy()

    # Same proxy set + same client partition for every method (depends only on seed).
    rng = np.random.default_rng(args.seed)
    n_proxy = int(round(len(xtr) * args.proxy_fraction))
    proxy = rng.choice(len(xtr), size=n_proxy, replace=False)
    pool = np.setdiff1d(np.arange(len(xtr)), proxy)
    parts = dirichlet_partition(labels, pool, rng)
    proxy_idx = torch.tensor(proxy, device=dev)
    sel_rng = np.random.default_rng(args.seed + 1)       # client / block selection
    gen = torch.Generator(device=dev)
    gen.manual_seed(args.seed + 2)                        # augmentation + batch sampling
    srv_gen = torch.Generator(device=dev)
    srv_gen.manual_seed(args.seed + 3)                    # server proxy batches

    torch.manual_seed(args.seed)
    glob = MODELS[args.model]().to(dev)                   # global (server) model
    work = MODELS[args.model]().to(dev)                   # reused for each client
    blocks, shared = model_parameter_blocks(glob)
    server_optimizer = None
    if args.method in ADAM_SERVER:
        server_optimizer = torch.optim.Adam(glob.parameters(), lr=args.server_lr,
                                            eps=args.server_tau)
    names = [k for k, _ in glob.named_parameters()]
    n_sel = max(1, int(round(args.num_clients * args.selection)))
    # Training passes: one pass = one full local epoch over a client's data.
    passes = np.zeros(args.num_clients, dtype=int)

    print(f'{args.method} dataset={args.dataset} model={args.model} seed={args.seed} '
          f'alpha={args.alpha} lr={args.lr} proxy={n_proxy} clients/round={n_sel} '
          f'device={dev}', flush=True)
    t0 = time.time()
    rows = []
    start_round = 0

    # Checkpoint = everything a round depends on, so a resumed run continues
    # the same trajectory. Only args that change the trajectory must match.
    ckpt_path = os.path.join(args.out_dir, f'{tag}.ckpt.pt')
    ckpt_keys = [k for k in vars(args) if k not in {'rounds', 'eval_every', 'ckpt_every',
                                                    'data_dir', 'out_dir', 'tag'}]

    def save_checkpoint(next_round):
        state = dict(next_round=next_round, rows=rows, passes=passes,
                     elapsed=time.time() - t0,
                     args={k: getattr(args, k) for k in ckpt_keys},
                     glob=glob.state_dict(),
                     server_optimizer=server_optimizer.state_dict() if server_optimizer else None,
                     sel_rng=sel_rng.bit_generator.state,
                     gen=gen.get_state(), srv_gen=srv_gen.get_state(),
                     torch_rng=torch.get_rng_state(),
                     cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
        torch.save(state, ckpt_path + '.tmp')
        os.replace(ckpt_path + '.tmp', ckpt_path)   # never leaves a half-written checkpoint

    if args.ckpt_every and os.path.exists(ckpt_path):
        state = torch.load(ckpt_path, map_location=dev, weights_only=False)
        saved = state['args']
        diff = {k: (saved.get(k), getattr(args, k)) for k in ckpt_keys if saved.get(k) != getattr(args, k)}
        if diff:
            raise SystemExit(f'checkpoint {ckpt_path} was made with different args: {diff}')
        glob.load_state_dict(state['glob'])
        if server_optimizer:
            server_optimizer.load_state_dict(state['server_optimizer'])
        sel_rng.bit_generator.state = state['sel_rng']
        gen.set_state(state['gen'].cpu())
        srv_gen.set_state(state['srv_gen'].cpu())
        torch.set_rng_state(state['torch_rng'].cpu())
        if state['cuda_rng'] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda_rng']])
        rows, passes = state['rows'], state['passes']
        start_round = state['next_round']
        t0 -= state['elapsed']
        print(f'resumed from {ckpt_path} at round {start_round}', flush=True)

    for rnd in range(start_round, args.rounds):
        lr = args.lr * args.lr_decay ** rnd
        chosen = sel_rng.choice(args.num_clients, size=n_sel, replace=False)
        # Balanced block assignment: shuffle a repeating 0,1,2,0,1,2,... list.
        block_of = sel_rng.permutation(np.arange(n_sel) % len(blocks))

        g_state = {k: v.detach().clone() for k, v in glob.named_parameters()}
        delta_sum = {k: torch.zeros_like(v) for k, v in g_state.items()}
        count = {k: 0 for k in names}

        # ---- clients: local training from the global model, then upload
        for c, b in zip(chosen, block_of):
            with torch.no_grad():
                for k, v in work.named_parameters():
                    v.copy_(g_state[k])
            idx = parts[c]
            opt = torch.optim.SGD(work.parameters(), lr=lr, weight_decay=args.weight_decay)
            work.train()
            for _ in range(args.E):
                perm = idx[torch.randperm(len(idx), device=dev, generator=gen)]
                for s in range(0, len(perm), args.batch_size):
                    bi = perm[s:s + args.batch_size]
                    opt.zero_grad()
                    F.cross_entropy(work(augment(xtr[bi], gen)), ytr[bi]).backward()
                    opt.step()
                passes[c] += 1
            upload = names if args.method in FULL_UPLOAD else blocks[b] + shared
            with torch.no_grad():
                wp = dict(work.named_parameters())
                for k in upload:                          # only these are sent
                    delta_sum[k] += wp[k] - g_state[k]
                    count[k] += 1

        # ---- server: aggregate each parameter over the clients that sent it
        if args.method in ADAM_SERVER:
            server_optimizer.zero_grad(set_to_none=True)
            for k, v in glob.named_parameters():
                v.grad = -delta_sum[k] / max(count[k], 1)
            server_optimizer.step()
        else:
            with torch.no_grad():
                for k, v in glob.named_parameters():
                    if count[k]:
                        v.add_(delta_sum[k] / count[k])

        if args.method == 'serverdata':                   # FedSPR refinement
            server_sgd_steps(glob, xtr, ytr, args.server_steps, lr * args.server_lr_scale,
                             srv_gen, proxy_idx)

        if rnd % args.eval_every == 0 or rnd == args.rounds - 1:
            acc, loss = evaluate(glob, xte, yte)
            visited = passes > 0
            rows.append((rnd, acc, loss, int(passes.sum()), int(visited.sum())))
            print(f'round {rnd:4d}  acc {acc:5.2f}  test_loss {loss:.4f}  '
                  f'passes {passes.sum():6d}  visited {visited.sum():3d}/'
                  f'{args.num_clients}  {time.time() - t0:6.0f}s', flush=True)
            with open(csv_path, 'w', newline='') as f:
                w = csv.writer(f)
                w.writerow(['round', 'accuracy', 'test_loss', 'total_passes', 'clients_visited'])
                w.writerows(rows)
            if not np.isfinite(loss):
                print('diverged')
                break
        if args.ckpt_every and (rnd + 1) % args.ckpt_every == 0 and rnd + 1 < args.rounds:
            save_checkpoint(rnd + 1)

    accs = [r[1] for r in rows]
    summary = dict(method=args.method, seed=args.seed, final_acc=accs[-1], best_acc=max(accs),
                   final_loss=rows[-1][2], seconds=time.time() - t0,
                   total_passes=int(passes.sum()),
                   clients_visited=int((passes > 0).sum()),
                   args=vars(args))
    with open(os.path.join(args.out_dir, f'{tag}.json'), 'w') as f:
        json.dump(summary, f, indent=1)
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)   # the run is complete; the json is the result
    print('done', json.dumps({k: v for k, v in summary.items() if k != 'args'}), flush=True)


if __name__ == '__main__':
    main()
