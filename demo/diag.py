"""诊断：真实帧 | 自编码重建 | 梦境第1/4/9/14步。
走一段会吃到目标的路径，看 char 和 goal 在哪一环节出问题。
用法： python3 diag.py [ckpt]   默认 model.pt
"""
import sys
import numpy as np, torch
from PIL import Image
import env as E
from model import WorldModel
from train import pick_device

ckpt = sys.argv[1] if len(sys.argv) > 1 else "model.pt"
dev = pick_device()
ck = torch.load(ckpt, map_location=dev)
m = WorldModel(zdim=ck["zdim"]).to(dev); m.load_state_dict(ck["state"]); m.train(False)

rng = np.random.default_rng(2)
e = E.RoomEnv(rng=rng)
start = e.reset(r=1, c=1, goal_idx=0)
acts = []
reals = [start]
for _ in range(15):
    a = e.greedy_action() if rng.random() < 0.85 else int(rng.integers(4))
    reals.append(e.step(a)); acts.append(a)

def t(img): return torch.from_numpy(np.transpose(img, (2, 0, 1))).float().unsqueeze(0).to(dev) / 255.
def show(x): return (np.transpose(x.detach().cpu().numpy()[0], (1, 2, 0)).clip(0, 1) * 255).astype(np.uint8)

with torch.no_grad():
    ae = show(m.dec(m.enc(t(start))))
    _, fr = m.rollout(m.enc(t(start)), torch.tensor([acts], device=dev))
    dreams = {k: show(fr[:, k - 1]) for k in (1, 4, 9, 14)}

def up(a): return np.kron(a, np.ones((4, 4, 1), dtype=np.uint8))
# 上排：真实对应帧；下排：起点AE + 各步梦境
top = np.hstack([up(start), up(reals[1]), up(reals[4]), up(reals[9]), up(reals[14])])
bot = np.hstack([up(ae), up(dreams[1]), up(dreams[4]), up(dreams[9]), up(dreams[14])])
gap = np.full((8, top.shape[1], 3), 90, dtype=np.uint8)
Image.fromarray(np.vstack([top, gap, bot])).save("diag.png")
print(f"saved diag.png  (上=真实 start/1/4/9/14, 下=AE(start)/梦境1/4/9/14)  ckpt={ckpt}")
