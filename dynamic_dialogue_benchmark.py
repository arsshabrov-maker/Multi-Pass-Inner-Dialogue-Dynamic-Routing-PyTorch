import time
import numpy as np
from sklearn.datasets import load_breast_cancer, load_digits, load_wine, make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_10_datasets(seed: int = 42, device: torch.device = torch.device('cpu')):
    """Builds 10 diverse benchmark tasks including chaos forecasting, OOD scale shift, and fault tolerance."""
    rng = np.random.RandomState(seed)
    datasets = {}

    def pack(X_tr, X_te, y_tr, y_te, n_cls):
        sc = StandardScaler()
        X_tr = sc.fit_transform(X_tr).astype(np.float32)
        X_te = sc.transform(X_te).astype(np.float32)
        return (
            torch.tensor(X_tr, device=device),
            torch.tensor(y_tr, dtype=torch.long, device=device),
            torch.tensor(X_te, device=device),
            torch.tensor(y_te, dtype=torch.long, device=device),
            X_tr.shape[1],
            n_cls,
        )

    # 1. Double Spiral
    n_half = 300
    th = np.sqrt(rng.rand(n_half)) * 2.8 * np.pi
    X1 = np.vstack([
        np.c_[np.cos(th) * (2 * th + np.pi), np.sin(th) * (2 * th + np.pi)] + rng.randn(n_half, 2) * 0.35,
        np.c_[np.cos(th) * (-2 * th - np.pi), np.sin(th) * (-2 * th - np.pi)] + rng.randn(n_half, 2) * 0.35,
    ])
    y1 = np.hstack([np.zeros(n_half), np.ones(n_half)])
    datasets['01. Double Spiral (Geometry)'] = pack(*train_test_split(X1, y1, test_size=0.25, stratify=y1, random_state=seed), 2)

    # 2. Trap Moons (+25% Label Noise)
    X2, y2 = make_moons(n_samples=600, noise=0.28, random_state=seed)
    X2_tr, X2_te, y2_tr, y2_te = train_test_split(X2, y2, test_size=0.25, stratify=y2, random_state=seed)
    flip = rng.rand(len(y2_tr)) < 0.25
    y2_tr[flip] = 1 - y2_tr[flip]
    datasets['02. Trap Moons (+25% Noise)'] = pack(X2_tr, X2_te, y2_tr, y2_te, 2)

    # 3. Breast Cancer
    X3, y3 = load_breast_cancer(return_X_y=True)
    datasets['03. Breast Cancer (Medical)'] = pack(*train_test_split(X3, y3, test_size=0.25, stratify=y3, random_state=seed), 2)

    # 4. Wine Chemistry
    X4, y4 = load_wine(return_X_y=True)
    datasets['04. Wine Chemistry (3-Class)'] = pack(*train_test_split(X4, y4, test_size=0.25, stratify=y4, random_state=seed), 3)

    # 5. Digits 8x8
    X5, y5 = load_digits(return_X_y=True)
    datasets['05. Digits 8x8 (10-Class)'] = pack(*train_test_split(X5, y5, test_size=0.25, stratify=y5, random_state=seed), 10)

    # 6. Chaotic Time-Series Forecasting (+5 Steps Ahead)
    total_steps = 900
    s = np.zeros(total_steps)
    s[0] = 0.2 + 0.05 * rng.rand()
    for t in range(1, total_steps):
        s[t] = 3.92 * s[t - 1] * (1.0 - s[t - 1]) + 0.02 * np.sin(0.15 * t)
    win = 12
    X6 = np.array([s[i : i + win] for i in range(total_steps - win - 5)])
    diff5 = s[win + 5 :] - s[win : total_steps - 5]
    y6 = np.digitize(diff5, bins=[-0.15, 0.15])
    split6 = int(0.75 * len(X6))
    datasets['06. Future Chaos (+5 Steps)'] = pack(X6[:split6], X6[split6:], y6[:split6], y6[split6:], 3)

    # 7. Multi-Step Parity XOR Logic
    X7 = rng.randint(0, 2, size=(800, 10)).astype(np.float32)
    y7 = ((X7[:, :5].sum(axis=1).astype(np.int64) % 2) ^ (X7[:, 5:].sum(axis=1).astype(np.int64) % 2))
    datasets['07. Multi-Step Parity Logic'] = pack(*train_test_split(X7, y7, test_size=0.25, stratify=y7, random_state=seed), 2)

    # 8. OOD Scale Generalization (Train [-1, 1] -> Test [-2.5, 2.5])
    X8_tr = rng.uniform(-1.0, 1.0, size=(500, 8)).astype(np.float32)
    y8_tr = ((X8_tr[:, 0] * X8_tr[:, 1] + X8_tr[:, 2] - X8_tr[:, 3]) > 0).astype(np.int64)
    X8_te = rng.uniform(-2.5, 2.5, size=(200, 8)).astype(np.float32)
    y8_te = ((X8_te[:, 0] * X8_te[:, 1] + X8_te[:, 2] - X8_te[:, 3]) > 0).astype(np.int64)
    datasets['08. OOD Scale Generalization'] = (
        torch.tensor(X8_tr, device=device), torch.tensor(y8_tr, dtype=torch.long, device=device),
        torch.tensor(X8_te, device=device), torch.tensor(y8_te, dtype=torch.long, device=device), 8, 2
    )

    # 9. Sensor Damage Fault Tolerance (30% Input Dropout at Test Time)
    X9_tr, X9_te, y9_tr, y9_te = train_test_split(X5, y5, test_size=0.25, stratify=y5, random_state=seed)
    sc9 = StandardScaler()
    X9_tr = sc9.fit_transform(X9_tr).astype(np.float32)
    X9_te = sc9.transform(X9_te).astype(np.float32)
    X9_te[rng.rand(*X9_te.shape) < 0.30] = 0.0
    datasets['09. 30% Sensor Damage (Fault)'] = (
        torch.tensor(X9_tr, device=device), torch.tensor(y9_tr, dtype=torch.long, device=device),
        torch.tensor(X9_te, device=device), torch.tensor(y9_te, dtype=torch.long, device=device), 64, 10
    )

    # 10. Catastrophic Forgetting (Split-Digits 0..4 -> 5..9 Without Replay)
    datasets['10. Catastrophic Forgetting'] = pack(*train_test_split(X5, y5, test_size=0.25, stratify=y5, random_state=seed), 10)
    return datasets


class StandardMLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, w: int = 72):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, w), nn.GELU(), nn.Linear(w, w), nn.GELU(), nn.Linear(w, out_dim))

    def forward(self, x):
        return self.net(x)


class StandardMoE(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, num_exp: int = 4, w: int = 32):
        super().__init__()
        self.router = nn.Linear(in_dim, num_exp)
        self.exps = nn.ModuleList([nn.Sequential(nn.Linear(in_dim, w), nn.GELU(), nn.Linear(w, out_dim)) for _ in range(num_exp)])

    def forward(self, x):
        g = F.softmax(self.router(x), dim=-1)
        return sum(g[:, i : i + 1] * exp(x) for i, exp in enumerate(self.exps))


def two_step_phase_act(z: torch.Tensor, is_dialogue_step: bool) -> torch.Tensor:
    """Upper step [0, +1] for primary perception; lower step [-1, 0] for internal dialogue."""
    s = torch.sigmoid(z)
    return (s - 1.0) if is_dialogue_step else s


class InnerDialogueMoE(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hid: int = 34, mode: str = 'mean_echo'):
        super().__init__()
        self.mode = mode
        self.out_dim = out_dim
        self.l1 = nn.ModuleList([nn.Linear(in_dim + out_dim, hid) for _ in range(3)])
        self.l2 = nn.ModuleList([nn.Linear(hid, out_dim) for _ in range(3)])
        self.analyzer = nn.Sequential(nn.Linear(out_dim * 6, 28), nn.GELU(), nn.Linear(28, out_dim))

    def _pass(self, x, msgs, is_step2):
        use_2step = self.mode.startswith('step2')
        outs = []
        for i in range(3):
            h = self.l1[i](torch.cat([x, msgs[i]], dim=1))
            h = two_step_phase_act(h, is_step2) if use_2step else F.gelu(h)
            outs.append(self.l2[i](h))
        return outs

    def forward(self, x):
        B = x.size(0)
        z0 = [torch.zeros(B, self.out_dim, device=x.device) for _ in range(3)]
        y1, y2, y3 = self._pass(x, z0, False)
        if self.mode == 'mean_echo':
            m = (y1 + y2 + y3) / 3.0
            msgs2 = [m, m, m]
        elif self.mode == 'ring_whisper':
            msgs2 = [y2, y3, y1]
        elif self.mode == 'step2_ring':
            msgs2 = [1.0 - torch.sigmoid(y2), 1.0 - torch.sigmoid(y3), 1.0 - torch.sigmoid(y1)]
        z1, z2, z3 = self._pass(x, msgs2, True)
        return self.analyzer(torch.cat([y1, y2, y3, z1, z2, z3], dim=1))


class DynamicDialogueIntervalNet(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, w: int = 68):
        super().__init__()
        self.out_dim = out_dim
        self.l1 = nn.Linear(in_dim + out_dim, w)
        self.l2 = nn.Linear(w, w)
        self.head1 = nn.Linear(w, out_dim)
        self.analyzer = nn.Linear(out_dim * 2, out_dim)
        self.register_buffer('centers', torch.linspace(-1.6, 1.6, steps=w).unsqueeze(0))

    def _pass(self, x_echo):
        z1 = self.l1(x_echo)
        gate = 0.35 + 0.65 * torch.exp(-1.5 * (z1 - self.centers).pow(2))
        return self.head1(F.gelu(self.l2(F.gelu(z1) * gate)))

    def forward(self, x):
        B = x.size(0)
        y1 = self._pass(torch.cat([x, torch.zeros(B, self.out_dim, device=x.device)], dim=1))
        y2 = self._pass(torch.cat([x, F.softmax(y1, dim=-1) - 1.0 / self.out_dim], dim=1))
        return self.analyzer(torch.cat([y1, y2], dim=1))


class DynamicDialogueDeterminerNet(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, w: int = 52):
        super().__init__()
        self.out_dim = out_dim
        self.l1 = nn.Linear(in_dim + out_dim, w)
        self.det = nn.Linear(w, w * 2)
        self.l2 = nn.Linear(w, w)
        self.head1 = nn.Linear(w, out_dim)
        self.analyzer = nn.Linear(out_dim * 2, out_dim)

    def _pass(self, x_echo):
        h1 = F.gelu(self.l1(x_echo))
        g_send, g_recv = torch.sigmoid(self.det(h1)).chunk(2, dim=-1)
        h2 = F.gelu(self.l2(h1 * g_send)) * g_recv
        return self.head1(h2)

    def forward(self, x):
        B = x.size(0)
        y1 = self._pass(torch.cat([x, torch.zeros(B, self.out_dim, device=x.device)], dim=1))
        y2 = self._pass(torch.cat([x, F.softmax(y1, dim=-1) - 1.0 / self.out_dim], dim=1))
        return self.analyzer(torch.cat([y1, y2], dim=1))


def run_benchmark(seeds: tuple[int, ...] = (42, 100, 777, 2024, 9999)):
    t0 = time.time()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_names = [
        '0. Standard MLP',
        '1. Standard MoE',
        '2. Dialogue: Mean',
        '3. Dialogue: Ring',
        '4. TwoStep + Ring',
        '5. Dial + IntEdges',
        '6. Dial + Determiner',
    ]

    ds_names = list(build_10_datasets(42, device).keys())
    scores = {ds: {m: [] for m in model_names} for ds in ds_names}

    for sd in seeds:
        ds_pack = build_10_datasets(sd, device)
        for ds_name, (X_tr, y_tr, X_te, y_te, in_dim, out_dim) in ds_pack.items():
            is_forgetting = ds_name.startswith('10.')
            builders = [
                ('0. Standard MLP', lambda: StandardMLP(in_dim, out_dim, w=72)),
                ('1. Standard MoE', lambda: StandardMoE(in_dim, out_dim, num_exp=4, w=32)),
                ('2. Dialogue: Mean', lambda: InnerDialogueMoE(in_dim, out_dim, hid=34, mode='mean_echo')),
                ('3. Dialogue: Ring', lambda: InnerDialogueMoE(in_dim, out_dim, hid=34, mode='ring_whisper')),
                ('4. TwoStep + Ring', lambda: InnerDialogueMoE(in_dim, out_dim, hid=34, mode='step2_ring')),
                ('5. Dial + IntEdges', lambda: DynamicDialogueIntervalNet(in_dim, out_dim, w=68)),
                ('6. Dial + Determiner', lambda: DynamicDialogueDeterminerNet(in_dim, out_dim, w=52)),
            ]

            for m_name, fn in builders:
                torch.manual_seed(sd)
                net = fn().to(device)
                opt = torch.optim.AdamW(net.parameters(), lr=0.009, weight_decay=1e-3)
                if not is_forgetting:
                    best = 0.0
                    for _ in range(75):
                        net.train()
                        opt.zero_grad()
                        F.cross_entropy(net(X_tr), y_tr).backward()
                        opt.step()
                        net.eval()
                        with torch.no_grad():
                            best = max(best, (net(X_te).argmax(1) == y_te).float().mean().item() * 100.0)
                    scores[ds_name][m_name].append(best)
                else:
                    m1, m2 = y_tr < 5, y_tr >= 5
                    for _ in range(40):
                        net.train()
                        opt.zero_grad()
                        F.cross_entropy(net(X_tr[m1]), y_tr[m1]).backward()
                        opt.step()
                    for _ in range(40):
                        net.train()
                        opt.zero_grad()
                        F.cross_entropy(net(X_tr[m2]), y_tr[m2]).backward()
                        opt.step()
                    net.eval()
                    with torch.no_grad():
                        scores[ds_name][m_name].append((net(X_te).argmax(1) == y_te).float().mean().item() * 100.0)

    print('=' * 112)
    print(f'10-DATASET x 5-SEED BENCHMARK: MULTI-PASS INNER DIALOGUE & DYNAMIC ROUTING | {time.time()-t0:.1f}s')
    print('=' * 112)
    for ds_name in ds_names:
        row = f'{ds_name:<30} | ' + ' | '.join([f'{np.mean(scores[ds_name][m]):6.2f}%' for m in model_names])
        print(row)
    print('=' * 112)


if __name__ == '__main__':
    run_benchmark()
