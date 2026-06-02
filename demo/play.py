"""在模型的"梦"里走动。方向键控制；世界全程只活在 latent 里。

  方向键 / WASD : 移动      R : 回到起点      ESC / 关闭窗口 : 退出

注意：本脚本加载完起始帧后就再也不碰老师环境了。小人怎么动、撞墙会停，
都是转移网络在 latent 空间里预测、解码器画出来的——代码里没有任何坐标。
"""
import numpy as np
import torch
import torch.nn.functional as F
import pygame

import env as E
from model import WorldModel, N_ACTIONS
from train import pick_device

SCALE = 9                      # 64 -> 576
W = E.FRAME * SCALE
BAR = 40


class Dreamer:
    """持有 latent 状态 (z,h)，对外只暴露 step(action)->frame。"""
    def __init__(self, ckpt="model.pt"):
        self.device = pick_device()
        ck = torch.load(ckpt, map_location=self.device)
        self.model = WorldModel(zdim=ck["zdim"]).to(self.device)
        self.model.load_state_dict(ck["state"])
        self.model.train(False)
        self._seed_frame = E.RoomEnv(rng=np.random.default_rng(0)).reset(r=1, c=1)
        self.reset()

    @torch.no_grad()
    def reset(self):
        o0 = torch.from_numpy(np.transpose(self._seed_frame, (2, 0, 1)))
        o0 = o0.float().unsqueeze(0).to(self.device) / 255.0
        self.z = self.model.enc(o0)
        self.h = self.model.trans.init_h(1, self.device)
        return self._seed_frame

    @torch.no_grad()
    def step(self, action):
        a = F.one_hot(torch.tensor([action], device=self.device), N_ACTIONS).float()
        self.z, self.h = self.model.trans.step(self.z, a, self.h)
        img = self.model.dec(self.z)[0].clamp(0, 1).cpu().numpy()
        return (np.transpose(img, (1, 2, 0)) * 255).astype(np.uint8)


def to_surface(frame_hw3):
    arr = np.transpose(frame_hw3, (1, 0, 2))     # (W,H,3) for pygame
    surf = pygame.surfarray.make_surface(arr)
    return pygame.transform.scale(surf, (W, W))


def main():
    dreamer = Dreamer()
    frame = dreamer._seed_frame

    pygame.init()
    screen = pygame.display.set_mode((W, W + BAR))
    pygame.display.set_caption("Implicit World Model — walking inside the dream")
    font = pygame.font.SysFont("menlo,monospace", 16)
    clock = pygame.time.Clock()

    keymap = {
        pygame.K_UP: E.UP, pygame.K_w: E.UP,
        pygame.K_DOWN: E.DOWN, pygame.K_s: E.DOWN,
        pygame.K_LEFT: E.LEFT, pygame.K_a: E.LEFT,
        pygame.K_RIGHT: E.RIGHT, pygame.K_d: E.RIGHT,
    }

    steps = 0
    running = True
    while running:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_ESCAPE:
                    running = False
                elif ev.key == pygame.K_r:
                    frame = dreamer.reset(); steps = 0

        pressed = pygame.key.get_pressed()
        action = E.STAY
        for k, a in keymap.items():
            if pressed[k]:
                action = a
                break
        frame = dreamer.step(action)
        if action != E.STAY:
            steps += 1

        screen.fill((12, 12, 18))
        screen.blit(to_surface(frame), (0, BAR))
        txt = font.render(f"steps={steps}   no coordinates, pure latent rollout   (R reset / ESC quit)",
                          True, (210, 210, 220))
        screen.blit(txt, (10, 12))
        pygame.display.flip()
        clock.tick(12)        # 每秒最多走 12 步

    pygame.quit()


if __name__ == "__main__":
    main()
