"""生成数据 + 训练纯隐式世界模型，保存到 model.pt。

用法：
    python3 train.py            # 默认，MPS 上约几分钟
    python3 train.py --quick    # 冒烟测试（很快，质量低）
"""
import argparse
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F

import env as E
from model import WorldModel, N_ACTIONS


_FG = None
FG_W = 40.0     # 前景(小人/目标)像素的额外权重

def _fg_mask(x):
    """像素是否接近小人或目标颜色（两者都小而关键）。x:(N,3,H,W)->(N,1,H,W)。"""
    global _FG
    if _FG is None or _FG.device != x.device:
        _FG = torch.tensor([E.C_BODY, E.C_GOAL], device=x.device).float() / 255.0  # (2,3)
    m = None
    for k in range(_FG.shape[0]):
        col = _FG[k].view(1, 3, 1, 1)
        d = ((x - col) ** 2).sum(1, keepdim=True)        # (N,1,H,W)
        hit = (d < 0.05).float()
        m = hit if m is None else torch.clamp(m + hit, 0, 1)
    return m


def wmse(pred, target):
    """对称前景加权 MSE：目标该有前景、或模型乱画前景，都重罚。
    避免模型靠'到处刷色'来逃避'漏画'的惩罚。"""
    fg = torch.clamp(_fg_mask(target) + _fg_mask(pred.detach()), 0, 1)
    w = 1.0 + FG_W * fg
    return (w * (pred - target) ** 2).mean()


def bar(it, total, t0, loss, width=30):
    """无依赖的原地刷新进度条。"""
    frac = it / total
    filled = int(width * frac)
    elapsed = time.time() - t0
    eta = elapsed / max(frac, 1e-9) - elapsed
    b = "█" * filled + "░" * (width - filled)
    sys.stdout.write(
        f"\r训练 |{b}| {frac*100:5.1f}%  {it}/{total}  "
        f"loss={loss:.4f}  用时{elapsed:4.0f}s  剩约{eta:4.0f}s"
    )
    sys.stdout.flush()
    if it == total:
        sys.stdout.write("\n")


def pick_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def gen_dataset(n_seq, seq_len, seed=0):
    """返回 obs uint8 (n_seq, seq_len+1, 3, 64, 64) 与 act int (n_seq, seq_len)。"""
    rng = np.random.default_rng(seed)
    e = E.RoomEnv(rng=rng)
    obs = np.empty((n_seq, seq_len + 1, E.FRAME, E.FRAME, 3), dtype=np.uint8)
    act = np.empty((n_seq, seq_len), dtype=np.int64)
    for i in range(n_seq):
        f, a = E.rollout(e, seq_len, rng)
        obs[i], act[i] = f, a
    # NHWC -> NCHW
    obs = np.transpose(obs, (0, 1, 4, 2, 3)).copy()
    return obs, act


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--n_seq", type=int, default=2400)
    ap.add_argument("--seq_len", type=int, default=18)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--iters", type=int, default=7000)
    ap.add_argument("--lr", type=float, default=8e-4)
    ap.add_argument("--zdim", type=int, default=96)
    ap.add_argument("--out", default="model.pt")
    args = ap.parse_args()

    if args.quick:
        args.n_seq, args.seq_len, args.batch = 300, 12, 16
        if not any(a.startswith("--iters") for a in sys.argv):
            args.iters = 500   # 仅在用户未显式指定时才用小值

    torch.manual_seed(0)
    np.random.seed(0)
    device = pick_device()
    print(f"device={device}  生成数据 n_seq={args.n_seq} seq_len={args.seq_len} ...")
    obs, act = gen_dataset(args.n_seq, args.seq_len)
    obs_t = torch.from_numpy(obs)            # uint8, 留在 CPU
    act_t = torch.from_numpy(act)
    print(f"数据 {obs.nbytes/1e6:.0f} MB")

    model = WorldModel(zdim=args.zdim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    rng = np.random.default_rng(123)

    t0 = time.time()
    model.train()
    for it in range(1, args.iters + 1):
        idx = rng.integers(0, args.n_seq, size=args.batch)
        o = obs_t[idx].to(device).float() / 255.0    # (B, L+1, 3,64,64)
        a = act_t[idx].to(device)                     # (B, L)
        B, Lp1 = o.shape[0], o.shape[1]
        L = Lp1 - 1

        # 全帧编码（用于 AE 锚定 & latent 一致性目标）
        z_all = model.enc(o.reshape(B * Lp1, 3, E.FRAME, E.FRAME)).reshape(B, Lp1, -1)

        tgt = o[:, 1:].reshape(B * L, 3, E.FRAME, E.FRAME)   # 下一帧目标

        # 1) 自编码锚定：只有这一项训练编码器，逼它把位置编码进 z（防 latent 坍缩）
        ae_loss = wmse(model.dec(z_all.reshape(B * Lp1, -1)),
                       o.reshape(B * Lp1, 3, E.FRAME, E.FRAME))

        # 动态损失喂入 detach 的 latent，不让它们反向拉动编码器去坍缩
        z_det = z_all.detach()

        # 2) teacher forcing：喂真实 latent 预测下一步（强信号）
        z_tf = model.teacher_forcing(z_det, a)               # (B,L,zdim)
        tf_pix = wmse(model.dec(z_tf.reshape(B * L, -1)), tgt)
        tf_z = F.mse_loss(z_tf, z_det[:, 1:])

        # 3) 自由滚动：纯 latent 连续预测（练长程稳定）
        zs, frames = model.rollout(z_det[:, 0], a)
        roll_pix = wmse(frames.reshape(B * L, 3, E.FRAME, E.FRAME), tgt)

        loss = ae_loss + tf_pix + 0.5 * tf_z + 0.5 * roll_pix
        opt.zero_grad()
        loss.backward()
        opt.step()

        if it % 5 == 0 or it == 1 or it == args.iters:
            bar(it, args.iters, t0, loss.item())

    torch.save({"state": model.state_dict(), "zdim": args.zdim}, args.out)
    print(f"已保存 {args.out}  总耗时 {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
