"""纯隐式世界模型：编码器 + 隐式转移(GRU) + 解码器。

世界只活在 32 维的 z 和 GRU 的隐藏状态 h 里——没有任何显式坐标/网格。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

import env as E

N_ACTIONS = 5
FEAT = E.FRAME // 16        # 4 个 stride-2 卷积后的特征图边长（48->3, 64->4）


class Encoder(nn.Module):
    """64x64x3 -> z(zdim)。把整帧画面压进一个隐向量。"""
    def __init__(self, zdim=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2, 1), nn.ReLU(),    # 64 -> 32
            nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(),   # 32 -> 16
            nn.Conv2d(64, 128, 4, 2, 1), nn.ReLU(),  # 16 -> 8
            nn.Conv2d(128, 256, 4, 2, 1), nn.ReLU(), # 8 -> 4
        )
        self.fc = nn.Linear(256 * FEAT * FEAT, zdim)

    def forward(self, x):
        h = self.net(x).flatten(1)
        return torch.tanh(self.fc(h))   # 把 z 限定到 [-1,1]，稳住 latent 空间


class Decoder(nn.Module):
    """z(zdim) -> 48x48x3，用 MLP 直接出像素。

    对这么小的画面，全连接解码比转置卷积更好：不会出现卷积"平铺"伪影，
    能把小人精确放到某一格。也更贴合"纯隐式"——latent 直接映射到全部像素。
    """
    def __init__(self, zdim=32):
        super().__init__()
        self.out = 3 * E.FRAME * E.FRAME
        self.net = nn.Sequential(
            nn.Linear(zdim, 1024), nn.ReLU(),
            nn.Linear(1024, 2048), nn.ReLU(),
            nn.Linear(2048, self.out),
        )

    def forward(self, z):
        x = torch.sigmoid(self.net(z))
        return x.view(-1, 3, E.FRAME, E.FRAME)


class Transition(nn.Module):
    """隐式转移：(z_t, 动作) -> z_{t+1}，并维护循环隐藏状态 h。"""
    def __init__(self, zdim=32, hdim=256):
        super().__init__()
        self.hdim = hdim
        self.gru = nn.GRUCell(zdim + N_ACTIONS, hdim)
        self.fc_z = nn.Linear(hdim, zdim)

    def init_h(self, batch, device):
        return torch.zeros(batch, self.hdim, device=device)

    def step(self, z, a_onehot, h):
        h = self.gru(torch.cat([z, a_onehot], dim=-1), h)
        z_next = torch.tanh(self.fc_z(h))   # 与编码器同一有界空间
        return z_next, h


class WorldModel(nn.Module):
    def __init__(self, zdim=32, hdim=256):
        super().__init__()
        self.zdim = zdim
        self.enc = Encoder(zdim)
        self.dec = Decoder(zdim)
        self.trans = Transition(zdim, hdim)

    def teacher_forcing(self, z_true, actions):
        """每步喂入真实 latent，预测下一步 z。信号强、收敛快。
        z_true: (B,T+1,zdim)，actions: (B,T)。返回预测 z (B,T,zdim)。"""
        B, T = actions.shape
        h = self.trans.init_h(B, z_true.device)
        preds = []
        for t in range(T):
            a = F.one_hot(actions[:, t], N_ACTIONS).float()
            zpred, h = self.trans.step(z_true[:, t], a, h)
            preds.append(zpred)
        return torch.stack(preds, 1)

    def rollout(self, z0, actions):
        """从 z0 出发，纯在 latent 里按 actions 自由滚动。
        actions: (B, T) long。返回预测的 z 序列 (B,T,zdim) 和解码画面 (B,T,3,64,64)。"""
        B, T = actions.shape
        device = z0.device
        h = self.trans.init_h(B, device)
        z = z0
        zs, frames = [], []
        for t in range(T):
            a = F.one_hot(actions[:, t], N_ACTIONS).float()
            z, h = self.trans.step(z, a, h)
            zs.append(z)
            frames.append(self.dec(z))
        return torch.stack(zs, 1), torch.stack(frames, 1)
