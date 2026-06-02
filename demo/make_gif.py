"""生成"真实世界 vs 模型梦境"并排对比 GIF。

左：老师环境的真实画面（ground truth）
右：纯隐式世界模型从同一起点、同一串动作，在 latent 里滚动解码出的"梦境"
"""
import numpy as np
import torch
import imageio.v2 as imageio
from PIL import Image, ImageDraw

import env as E
from model import WorldModel, N_ACTIONS
from train import pick_device

SCALE = 4          # 64 -> 256
LABEL_H = 22
GAP = 10
N_STEPS = 44       # 演示步数


def up(frame_hw3):
    return np.kron(frame_hw3, np.ones((SCALE, SCALE, 1), dtype=np.uint8))


def label(text, w):
    img = Image.new("RGB", (w, LABEL_H), (15, 15, 22))
    d = ImageDraw.Draw(img)
    d.text((6, 5), text, fill=(220, 220, 230))
    return np.array(img)


def main(out="real_vs_dream.gif", ckpt="model.pt"):
    device = pick_device()
    ck = torch.load(ckpt, map_location=device)
    model = WorldModel(zdim=ck["zdim"]).to(device)
    model.load_state_dict(ck["state"])
    model.train(False)   # 推理模式

    # 真实环境 rollout：用目标导向策略生成一段会去吃目标的动作
    rng = np.random.default_rng(0)
    e = E.RoomEnv(rng=rng)
    start = e.reset(r=1, c=1, goal_idx=0)
    real = [start]
    ACTIONS = []
    for _ in range(N_STEPS):
        a = e.greedy_action() if rng.random() < 0.82 else int(rng.integers(4))
        real.append(e.step(a))
        ACTIONS.append(a)
    real = np.stack(real)  # (T+1, 64,64,3)

    # 模型梦境：编码起点 -> 纯 latent 滚动（同一串动作）
    with torch.no_grad():
        o0 = torch.from_numpy(np.transpose(start, (2, 0, 1))).float().unsqueeze(0).to(device) / 255.0
        z0 = model.enc(o0)
        acts = torch.tensor(ACTIONS, dtype=torch.long, device=device).unsqueeze(0)
        _, frames = model.rollout(z0, acts)             # (1,T,3,64,64)
        dream = (frames[0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
        dream = np.transpose(dream, (0, 2, 3, 1))       # (T,64,64,3)
    # 梦境第 0 帧用起点本身，对齐长度
    dream = np.concatenate([start[None], dream], 0)

    W = E.FRAME * SCALE
    lab_real = label("REAL  (laoshi env)", W)
    lab_dream = label("DREAM (implicit, no coords)", W)
    gap_col = np.full((LABEL_H + W, GAP, 3), 8, dtype=np.uint8)

    out_frames = []
    for r, d in zip(real, dream):
        col_r = np.vstack([lab_real, up(r)])
        col_d = np.vstack([lab_dream, up(d)])
        out_frames.append(np.hstack([col_r, gap_col, col_d]))

    imageio.mimsave(out, out_frames, duration=0.18, loop=0)
    print(f"已写 {out}  共 {len(out_frames)} 帧")


if __name__ == "__main__":
    main()
