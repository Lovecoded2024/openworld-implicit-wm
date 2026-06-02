"""老师环境：俯视像素房间 + 会撞墙的小人 + 可收集的目标点。

注意：这个环境只用来 (1) 生成训练数据 (2) 做对比 GIF。
交互式 demo（play.py）完全不会用到它——那时世界只活在神经网络的 latent 里。

目标点机制：金色目标停在某个格子；小人走到它上面就"吃掉"它，
目标随即按固定顺序跳到下一个预设点。这是一个确定性的"事件 + 物体关系"动态，
模型需要靠 GRU 的记忆学会它。
"""
import numpy as np

FRAME = 64          # 渲染出的画面边长（像素）
GRID = 8            # 网格边长（含四周墙）
CELL = FRAME // GRID  # 每格像素数 = 8

# 动作
UP, DOWN, LEFT, RIGHT, STAY = 0, 1, 2, 3, 4
N_ACTIONS = 5
_DELTA = {UP: (-1, 0), DOWN: (1, 0), LEFT: (0, -1), RIGHT: (0, 1), STAY: (0, 0)}

# 内部障碍块（行, 列），坐标在 1..GRID-2 之间（这里 1..6）
OBSTACLES = [(3, 4), (5, 2)]
# 目标点按此顺序循环出现
GOAL_SPOTS = [(1, 6), (6, 5), (4, 1)]

# 调色板 (R,G,B)
C_FLOOR = (28, 30, 44)
C_WALL = (96, 84, 70)
C_OBST = (170, 96, 60)
C_BODY = (90, 205, 145)     # 小人
C_GOAL = (235, 205, 70)     # 目标点（金色）
C_EYE = (18, 18, 22)


def _is_blocked(r, c):
    """该格是否不可进入（墙或障碍）。"""
    if r <= 0 or c <= 0 or r >= GRID - 1 or c >= GRID - 1:
        return True
    if (r, c) in OBSTACLES:
        return True
    return False


class RoomEnv:
    def __init__(self, rng=None):
        self.rng = rng or np.random.default_rng()
        self.reset()

    def reset(self, r=None, c=None, goal_idx=0):
        if r is None or c is None:
            free = [(i, j) for i in range(1, GRID - 1) for j in range(1, GRID - 1)
                    if not _is_blocked(i, j) and (i, j) not in GOAL_SPOTS]
            r, c = free[self.rng.integers(len(free))]
        self.r, self.c, self.facing = r, c, DOWN
        self.goal_idx = goal_idx % len(GOAL_SPOTS)
        return self.render()

    def goal(self):
        return GOAL_SPOTS[self.goal_idx]

    def step(self, action):
        dr, dc = _DELTA[action]
        if action != STAY:
            self.facing = action  # 即使撞墙也朝向尝试方向
            nr, nc = self.r + dr, self.c + dc
            if not _is_blocked(nr, nc):
                self.r, self.c = nr, nc
        # 收集目标 → 目标跳到下一个预设点
        if (self.r, self.c) == self.goal():
            self.goal_idx = (self.goal_idx + 1) % len(GOAL_SPOTS)
        return self.render()

    def greedy_action(self):
        """朝当前目标点贪心移动（用于生成含收集事件的数据）。"""
        tr, tc = self.goal()
        dr, dc = tr - self.r, tc - self.c
        cand = []
        if abs(dr) >= abs(dc):
            cand = [DOWN if dr > 0 else UP, RIGHT if dc > 0 else LEFT]
        else:
            cand = [RIGHT if dc > 0 else LEFT, DOWN if dr > 0 else UP]
        for a in cand:
            ddr, ddc = _DELTA[a]
            if not _is_blocked(self.r + ddr, self.c + ddc):
                return a
        return int(self.rng.integers(4))

    def render(self):
        """返回 (FRAME, FRAME, 3) uint8 画面。"""
        img = np.zeros((FRAME, FRAME, 3), dtype=np.uint8)
        img[:, :] = C_FLOOR
        for i in range(GRID):
            for j in range(GRID):
                if i == 0 or j == 0 or i == GRID - 1 or j == GRID - 1:
                    self._fill_cell(img, i, j, C_WALL)
        for (i, j) in OBSTACLES:
            self._fill_cell(img, i, j, C_OBST)
        gr, gc = self.goal()
        self._fill_cell(img, gr, gc, C_GOAL)   # 目标点
        self._draw_char(img)                    # 小人画在最上层
        return img

    def _fill_cell(self, img, i, j, color):
        y0, x0 = i * CELL, j * CELL
        img[y0:y0 + CELL, x0:x0 + CELL] = color

    def _draw_char(self, img):
        y0, x0 = self.r * CELL, self.c * CELL
        img[y0 + 1:y0 + CELL - 1, x0 + 1:x0 + CELL - 1] = C_BODY
        cy, cx = y0 + CELL // 2, x0 + CELL // 2
        off = {UP: (-2, 0), DOWN: (1, 0), LEFT: (0, -2), RIGHT: (0, 2), STAY: (0, 0)}[self.facing]
        ey, ex = cy + off[0], cx + off[1]
        for dx in (-2, 1):
            yy = np.clip(ey, y0 + 1, y0 + CELL - 2)
            xx = np.clip(ex + dx, x0 + 1, x0 + CELL - 2)
            img[yy, xx] = C_EYE


def rollout(env, length, rng):
    """带目标导向的随机策略走一段，返回 frames[length+1], actions[length]."""
    frames = [env.reset()]
    actions = []
    last = rng.integers(4)
    for _ in range(length):
        rp = rng.random()
        if rp < 0.60:
            a = env.greedy_action()        # 大概率奔向目标 → 制造收集事件
        elif rp < 0.85:
            a = last                       # 沿用方向 → 连贯走廊/撞墙
        elif rp < 0.93:
            a = STAY
        else:
            a = int(rng.integers(4))
        frames.append(env.step(a))
        actions.append(a)
        if a != STAY:
            last = a
    return np.stack(frames), np.array(actions, dtype=np.int64)


if __name__ == "__main__":
    from PIL import Image
    e = RoomEnv(rng=np.random.default_rng(0))
    e.reset(r=1, c=1)
    Image.fromarray(e.render()).resize((256, 256), Image.NEAREST).save("env_preview.png")
    print("wrote env_preview.png  frame", e.render().shape, " goal", e.goal())
