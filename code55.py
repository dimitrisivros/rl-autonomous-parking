import math
import sys
from collections import deque

import numpy as np
import pygame
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 1. Small helpers
# ============================================================

def wrap_angle(angle):
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def angle_error(target, current):
    return wrap_angle(target - current)


# ============================================================
# 2. Car dynamics
# ============================================================

def car_dynamics(x, u):
    px, py, theta, speed = x
    steering, accel = u
    wheelbase = 2.5

    return np.array([
        speed * np.cos(theta),
        speed * np.sin(theta),
        (speed / wheelbase) * np.tan(steering),
        accel,
    ], dtype=np.float64)


def car_rk4(x, u, dt=0.1):
    f1 = car_dynamics(x, u)
    f2 = car_dynamics(x + 0.5 * dt * f1, u)
    f3 = car_dynamics(x + 0.5 * dt * f2, u)
    f4 = car_dynamics(x + dt * f3, u)

    return x + (dt / 6.0) * (f1 + 2.0 * f2 + 2.0 * f3 + f4)


# ============================================================
# 3. Collision and geometry
# ============================================================

def get_corners(cx, cy, theta, length, width):
    half_l = length / 2.0
    half_w = width / 2.0

    ct = np.cos(theta)
    st = np.sin(theta)

    local = [
        (half_l, half_w),
        (half_l, -half_w),
        (-half_l, -half_w),
        (-half_l, half_w),
    ]

    corners = []
    for lx, ly in local:
        wx = cx + ct * lx - st * ly
        wy = cy + st * lx + ct * ly
        corners.append(np.array([wx, wy], dtype=np.float64))

    return corners


def project_polygon(corners, axis):
    dots = [np.dot(corner, axis) for corner in corners]
    return min(dots), max(dots)


def check_collision(cx1, cy1, t1, l1, w1, cx2, cy2, t2, l2, w2):
    c1 = get_corners(cx1, cy1, t1, l1, w1)
    c2 = get_corners(cx2, cy2, t2, l2, w2)

    for theta in (t1, t2):
        axes = [
            np.array([np.cos(theta), np.sin(theta)], dtype=np.float64),
            np.array([-np.sin(theta), np.cos(theta)], dtype=np.float64),
        ]

        for axis in axes:
            min1, max1 = project_polygon(c1, axis)
            min2, max2 = project_polygon(c2, axis)

            if max1 < min2 or max2 < min1:
                return False

    return True


def point_in_rectangle(point, corners):
    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    d1 = cross(corners[0], corners[1], point)
    d2 = cross(corners[1], corners[2], point)
    d3 = cross(corners[2], corners[3], point)
    d4 = cross(corners[3], corners[0], point)
    has_neg = d1 < 0 or d2 < 0 or d3 < 0 or d4 < 0
    has_pos = d1 > 0 or d2 > 0 or d3 > 0 or d4 > 0
    return not (has_neg and has_pos)

def compute_overlap(car_cx, car_cy, car_theta, car_l, car_w,spot_cx, spot_cy, spot_theta, spot_l, spot_w):
    car_corners = get_corners(car_cx, car_cy, car_theta, car_l, car_w)
    spot_corners = get_corners(spot_cx, spot_cy, spot_theta, spot_l, spot_w)
    points = car_corners + [np.array([car_cx, car_cy], dtype=np.float64)]
    inside = sum(1 for point in points if point_in_rectangle(point, spot_corners))
    return inside / len(points)

# ============================================================
# 4. Parking environment
# ============================================================

class ParkingEnv:
    def __init__(self):
        self.car_length = 4.5
        self.car_width = 2.0

        self.spot_x = 0.0
        self.spot_y = -2.5
        self.spot_theta = 0.0

        self.spot_length = self.car_length * 1.35
        self.spot_width = self.car_width * 1.25

        self.max_speed = 3.0
        self.max_steering = np.pi / 4.0
        self.max_accel = 2.0
        self.dt = 0.1
        self.max_steps = 300

        gap = self.spot_length
        self.parked_cars = [
            (self.spot_x - gap, self.spot_y, self.spot_theta),
            (self.spot_x + gap, self.spot_y, self.spot_theta),
        ]

        self.sidewalk_y = self.spot_y - self.spot_width / 2.0 - 0.35

        self.max_phase = 4
        self.curriculum_phase = 0
        self.success_history = deque(maxlen=25)

        self.state_dim = 11
        self.action_dim = 2

        self.steps = 0
        self.collision = False
        self.success = False
        self.raw_state = None
        self.prev_potential = None
        self.prev_overlap = 0.0

        self.reset()

    def reset(self):
        self.steps = 0
        self.collision = False
        self.success = False

        phase = self.curriculum_phase

        if phase == 0:
            px = self.spot_x + np.random.uniform(-0.7, 0.7)
            py = self.spot_y + np.random.uniform(-0.15, 0.15)
            theta_noise = 0.12
        elif phase == 1:
            px = self.spot_x + np.random.uniform(-0.5, 0.9)
            py = self.spot_y + np.random.uniform(-0.10, 0.45)
            theta_noise = 0.18
        elif phase == 2:
            px = self.spot_x + np.random.uniform(1.4, 4.2)
            py = np.random.uniform(-0.2, 1.2)
            theta_noise = 0.22
        elif phase == 3:
            px = self.spot_x + np.random.uniform(5.5, 9.5)
            py = np.random.uniform(0.6, 2.6)
            theta_noise = 0.25
        else:
            px = self.spot_x + np.random.uniform(8.0, 13.0)
            py = np.random.uniform(1.2, 3.2)
            theta_noise = 0.28


        theta = wrap_angle(self.spot_theta + np.random.uniform(-theta_noise, theta_noise))
        speed = np.random.uniform(-0.1, 0.1)

        self.raw_state = np.array([px, py, theta, speed], dtype=np.float64)
        self.prev_potential = self._parking_potential(self.raw_state)
        self.prev_overlap = self._overlap()

        return self._obs()

    def advance_curriculum(self, success):
        self.success_history.append(float(success))

        if len(self.success_history) < self.success_history.maxlen:
            return

        success_rate = float(np.mean(self.success_history))
        if success_rate >= 0.70 and self.curriculum_phase < self.max_phase:
            self.curriculum_phase += 1
            self.success_history.clear()
            print(f"Curriculum advanced to phase {self.curriculum_phase}")

    def _parking_potential(self, raw_state):
        px, py, theta, speed = raw_state
        dx = self.spot_x - px
        dy = self.spot_y - py
        dist = np.hypot(dx, dy)
        heading = abs(angle_error(self.spot_theta, theta))

        return dist + 2.0 * heading + 0.15 * abs(speed)

    def _pose_terms(self):
        px, py, theta, speed = self.raw_state
        dx = self.spot_x - px
        dy = self.spot_y - py
        dist = np.hypot(dx, dy)
        dtheta = angle_error(self.spot_theta, theta)

        rel_x = np.cos(theta) * dx + np.sin(theta) * dy #Crucial(brake or accelerate?)
        rel_y = -np.sin(theta) * dx + np.cos(theta) * dy # Crucial

        return dx, dy, dist, dtheta, rel_x, rel_y, speed

    def _obs(self):
        px, py, theta, speed = self.raw_state
        dx, dy, dist, dtheta, rel_x, rel_y, _ = self._pose_terms()

        return np.array([
            np.cos(theta),
            np.sin(theta),
            speed / self.max_speed,
            dx / 20.0,
            dy / 12.0,
            np.cos(dtheta),
            np.sin(dtheta),
            dist / 20.0,
            rel_x / 20.0,
            rel_y / 12.0,
            self.curriculum_phase / max(1, self.max_phase),
        ], dtype=np.float32)

    def _has_collision(self):
        px, py, theta, _ = self.raw_state

        for pcx, pcy, ptheta in self.parked_cars:
            if check_collision(
                px, py, theta, self.car_length, self.car_width,
                pcx, pcy, ptheta, self.car_length, self.car_width
            ):
                return True

        car_corners = get_corners(px, py, theta, self.car_length, self.car_width)
        if any(corner[1] < self.sidewalk_y for corner in car_corners):
            return True

        return False

    def _out_of_bounds(self):
        px, py, _, _ = self.raw_state
        return abs(px) > 9.0 or py > 11.0 or py < -11.0 

    def _overlap(self):
        px, py, theta, _ = self.raw_state
        return compute_overlap(
            px, py, theta, self.car_length, self.car_width,
            self.spot_x, self.spot_y, self.spot_theta,
            self.spot_length, self.spot_width
        )

    def guided_action(self, noise=0.0):
        px, py, theta, speed = self.raw_state
        dx, dy, dist, dtheta, rel_x, rel_y, _ = self._pose_terms()
        height_above_spot = py - self.spot_y

        if height_above_spot > 0.45 and px > self.spot_x - 0.8:
            desired_theta = np.clip(0.18 + 0.16 * height_above_spot, 0.25, 0.65)
            target_speed = -1.0 if dist > 2.0 else -0.55
        else:
            desired_theta = self.spot_theta
            if dist > 1.2:
                target_speed = np.clip(0.55 * rel_x, -0.9, 0.4)
            else:
                target_speed = np.clip(0.45 * rel_x, -0.45, 0.45)

        accel = np.clip(2.2 * (target_speed - speed), -self.max_accel, self.max_accel)

        steering = -1.8 * angle_error(desired_theta, theta) + 0.15 * rel_y

        if dist < 1.2:
            steering = -1.8 * dtheta + 0.20 * rel_y

        steering = np.clip(steering, -self.max_steering, self.max_steering)

        action = np.array([steering, accel], dtype=np.float32)
        if noise > 0.0:
            action += np.array([
                np.random.normal(0.0, noise * self.max_steering),
                np.random.normal(0.0, noise * self.max_accel),
            ], dtype=np.float32)

        action[0] = np.clip(action[0], -self.max_steering, self.max_steering)
        action[1] = np.clip(action[1], -self.max_accel, self.max_accel)
        return action

    def step(self, action):
        self.steps += 1

        u = np.array([
            np.clip(action[0], -self.max_steering, self.max_steering),
            np.clip(action[1], -self.max_accel, self.max_accel),
        ], dtype=np.float64)

        self.raw_state = car_rk4(self.raw_state, u, self.dt)
        self.raw_state[2] = wrap_angle(self.raw_state[2])
        self.raw_state[3] = np.clip(self.raw_state[3], -self.max_speed, self.max_speed)

        px, py, theta, speed = self.raw_state
        dx, dy, dist, dtheta, rel_x, rel_y, _ = self._pose_terms()
        abs_dtheta = abs(dtheta)

        overlap = self._overlap()

        self.collision = self._has_collision()
        if self.collision:
            return self._obs(), -120.0, True, {
                "collision": True,
                "success": False,
                "timeout": False,
                "terminal": True,
                "overlap": overlap,
            }

        if self._out_of_bounds():
            return self._obs(), -120.0, True, {
                "collision": False,
                "success": False,
                "timeout": False,
                "terminal": True,
                "overlap": overlap,
            }

        current_potential = self._parking_potential(self.raw_state)
        progress = self.prev_potential - current_potential
        self.prev_potential = current_potential
        overlap_progress = overlap - self.prev_overlap
        self.prev_overlap = overlap

        reward = -0.02
        reward += 8.0 * progress
        reward += 20.0 * overlap_progress
        reward -= 0.035 * dist
        reward -= 0.10 * abs(speed) if dist < 4.0 else 0.0
        reward -= 0.02 * (u[0] / self.max_steering) ** 2
        reward -= 0.01 * (u[1] / self.max_accel) ** 2

        if px > self.spot_x + 0.7 and py > self.spot_y + 0.4 and speed < -0.05:
            reward += 0.08 * abs(speed)

        if dist < 4.0 and speed > 0.7:
            reward -= 0.4 * speed

        heading_score = max(0.0, 1.0 - abs_dtheta / (np.pi / 2.0))
        reward += 0.75 * overlap * heading_score

        if overlap >= 0.6 and abs_dtheta < 0.30:
            reward += 1.5 * overlap

        self.success = (
            overlap >= 0.80
            and dist < 0.95
            and abs_dtheta < 0.22
            and abs(speed) < 0.35
        )

        if self.success:
            reward += 1000.0
            return self._obs(), reward, True, {
                "collision": False,
                "success": True,
                "timeout": False,
                "terminal": True,
                "overlap": overlap,
            }

        timeout = self.steps >= self.max_steps
        if timeout:
            reward -= 50.0

        return self._obs(), reward, timeout, {
            "collision": False,
            "success": False,
            "timeout": timeout,
            "terminal": False,
            "overlap": overlap,
        }

    def get_raw(self):
        return self.raw_state.copy()


# ============================================================
# 5. Replay buffer
# ============================================================

class ReplayBuffer:
    def __init__(self, state_dim, action_dim, max_size=int(2e5)):
        self.max_size = max_size
        self.ptr = 0
        self.size = 0
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.S = np.zeros((max_size, state_dim), dtype=np.float32)
        self.A = np.zeros((max_size, action_dim), dtype=np.float32)
        self.NS = np.zeros((max_size, state_dim), dtype=np.float32)
        self.R = np.zeros((max_size, 1), dtype=np.float32)
        self.D = np.zeros((max_size, 1), dtype=np.float32)

    def add(self, s, a, ns, r, terminal):
        self.S[self.ptr] = s
        self.A[self.ptr] = a
        self.NS[self.ptr] = ns
        self.R[self.ptr] = r
        self.D[self.ptr] = terminal

        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def sample(self, batch_size):
        idx = np.random.randint(0, self.size, size=batch_size)

        def to_tensor(array):
            return torch.as_tensor(array[idx], dtype=torch.float32, device=self.device)

        return (
            to_tensor(self.S),
            to_tensor(self.A),
            to_tensor(self.NS),
            to_tensor(self.R),
            to_tensor(1.0 - self.D),
        )


# ============================================================
# 6. Soft Actor-Critic
# ============================================================

LOG_STD_MIN = -5.0
LOG_STD_MAX = 2.0


class SACActorNet(nn.Module):
    def __init__(self, state_dim, hidden_dim, action_dim):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.mean = nn.Linear(hidden_dim, action_dim)
        self.log_std = nn.Linear(hidden_dim, action_dim)

    def forward(self, x):
        h = self.net(x)
        mean = self.mean(h)
        log_std = self.log_std(h).clamp(LOG_STD_MIN, LOG_STD_MAX)
        return mean, log_std

    def sample(self, x):
        mean, log_std = self(x)
        std = log_std.exp()
        normal = torch.distributions.Normal(mean, std)
        u = normal.rsample()
        action = torch.tanh(u)

        log_prob = normal.log_prob(u) - torch.log(1.0 - action.pow(2) + 1e-6)
        log_prob = log_prob.sum(dim=-1, keepdim=True)

        return action, log_prob


class SACCriticNet(nn.Module):
    def __init__(self, state_dim, hidden_dim, action_dim):
        super().__init__()

        self.q1 = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

        self.q2 = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, state, action):
        sa = torch.cat([state, action], dim=1)
        return self.q1(sa), self.q2(sa)


class SAC:
    def __init__(self, state_dim, action_dim, max_action,
                 hidden_dim=256, gamma=0.99, tau=0.005, lr=3e-4):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.gamma = gamma
        self.tau = tau
        self.max_action = torch.as_tensor(max_action, dtype=torch.float32, device=self.device)

        self.actor = SACActorNet(state_dim, hidden_dim, action_dim).to(self.device)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)

        self.critic = SACCriticNet(state_dim, hidden_dim, action_dim).to(self.device)
        self.critic_target = SACCriticNet(state_dim, hidden_dim, action_dim).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=lr)

        self.target_entropy = -float(action_dim)
        self.log_alpha = torch.zeros(1, requires_grad=True, device=self.device)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=lr)
        self.alpha = self.log_alpha.exp().item()

    def select_action(self, state, deterministic=False):
        state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)

        with torch.no_grad():
            if deterministic:
                mean, _ = self.actor(state_t)
                action = torch.tanh(mean)
            else:
                action, _ = self.actor.sample(state_t)

        return (action * self.max_action).cpu().numpy()[0]

    def _soft_update(self):
        with torch.no_grad():
            for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
                target_param.data.mul_(1.0 - self.tau)
                target_param.data.add_(self.tau * param.data)

    def train_step(self, buffer, batch_size=256):
        state, action, next_state, reward, not_done = buffer.sample(batch_size)

        with torch.no_grad():
            next_action_norm, next_log_pi = self.actor.sample(next_state)
            next_action = next_action_norm * self.max_action
            target_q1, target_q2 = self.critic_target(next_state, next_action)
            target_q = torch.min(target_q1, target_q2) - self.alpha * next_log_pi
            y = reward + self.gamma * not_done * target_q

        q1, q2 = self.critic(state, action)
        critic_loss = F.mse_loss(q1, y) + F.mse_loss(q2, y)

        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()

        new_action_norm, log_pi = self.actor.sample(state)
        new_action = new_action_norm * self.max_action
        q1_new, q2_new = self.critic(state, new_action)
        q_new = torch.min(q1_new, q2_new)
        actor_loss = (self.alpha * log_pi - q_new).mean()

        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()

        alpha_loss = -(self.log_alpha * (log_pi + self.target_entropy).detach()).mean()

        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        self.alpha_opt.step()
        self.alpha = self.log_alpha.exp().item()

        self._soft_update()

        return {
            "critic_loss": critic_loss.item(),
            "actor_loss": actor_loss.item(),
            "alpha": self.alpha,
            "alpha_loss": alpha_loss.item(),
        }


# ============================================================
# 7. Pygame visualization
# ============================================================

W = 900
H = 620
SCALE = 25

WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
DGRAY = (70, 70, 70)
RED = (220, 50, 50)
GREEN = (50, 200, 50)
BLUE = (50, 100, 220)
YELLOW = (255, 220, 0)
ORANGE = (255, 140, 0)
LBLUE = (173, 216, 230)


def w2s(x, y):
    sx = W // 2 + int(x * SCALE)
    sy = H // 2 - int(y * SCALE)
    return sx, sy


def draw_car(surface, x, y, theta, color, car_length=4.5, car_width=2.0):
    half_l = car_length * SCALE / 2.0
    half_w = car_width * SCALE / 2.0

    ct = math.cos(theta)
    st = math.sin(theta)
    sx, sy = w2s(x, y)

    points = []
    for lx, ly in [(half_l, half_w), (half_l, -half_w), (-half_l, -half_w), (-half_l, half_w)]:
        px = sx + ct * lx - st * ly
        py = sy - st * lx - ct * ly
        points.append((px, py))

    pygame.draw.polygon(surface, color, points)
    pygame.draw.polygon(surface, BLACK, points, 2)

    front_x = sx + ct * half_l * 0.75
    front_y = sy - st * half_l * 0.75
    pygame.draw.line(surface, BLACK, (sx, sy), (front_x, front_y), 3)


def draw_spot(surface, x, y, theta, spot_length, spot_width):
    half_l = spot_length * SCALE / 2.0
    half_w = spot_width * SCALE / 2.0

    ct = math.cos(theta)
    st = math.sin(theta)
    sx, sy = w2s(x, y)

    points = []
    for lx, ly in [(half_l, half_w), (half_l, -half_w), (-half_l, -half_w), (-half_l, half_w)]:
        px = sx + ct * lx - st * ly
        py = sy - st * lx - ct * ly
        points.append((px, py))

    pygame.draw.polygon(surface, LBLUE, points)
    pygame.draw.polygon(surface, BLUE, points, 3)


def draw_hud(surface, font, ep, step, phase, reward, total, alpha, collision, success):
    pygame.draw.rect(surface, DGRAY, (0, 0, W, 55))

    items = [
        f"Ep: {ep}",
        f"Step: {step}",
        f"Phase: {phase}",
        f"R: {reward:.1f}",
        f"Tot: {total:.1f}",
        f"alpha: {alpha:.3f}",
    ]

    for i, text in enumerate(items):
        surface.blit(font.render(text, True, WHITE), (10 + i * 120, 18))

    if collision:
        surface.blit(font.render("COLLISION", True, RED), (W - 145, 18))
    elif success:
        surface.blit(font.render("PARKED", True, GREEN), (W - 115, 18))


def draw_graph(surface, returns, font):
    rect = pygame.Rect(10, H - 115, 310, 105)
    pygame.draw.rect(surface, (20, 20, 20), rect)
    pygame.draw.rect(surface, DGRAY, rect, 1)
    surface.blit(font.render("Returns", True, WHITE), (14, H - 112))

    if len(returns) < 2:
        return

    last = returns[-min(len(returns), 308):]
    max_abs = max(abs(ret) for ret in last) + 1.0

    for i in range(1, len(last)):
        y1 = H - 62 - int(last[i - 1] / max_abs * 45)
        y2 = H - 62 - int(last[i] / max_abs * 45)
        y1 = max(H - 115, min(H - 10, y1))
        y2 = max(H - 115, min(H - 10, y2))
        pygame.draw.line(surface, GREEN, (12 + i, y1), (13 + i, y2), 1)

    pygame.draw.line(surface, YELLOW, (12, H - 62), (320, H - 62), 1)


def render_scene(screen, font, env, episode, step, last_reward, episode_return,
                 alpha, returns, info):
    raw = env.get_raw()
    px, py, theta, _ = raw

    screen.fill((130, 130, 130))

    _, road_bottom_y = w2s(0, 0.0)
    _, sidewalk_py = w2s(0, env.sidewalk_y)
    road_top_y = H // 2 - int(6 * SCALE)

    pygame.draw.rect(screen, (70, 70, 70), (0, road_top_y, W, road_bottom_y - road_top_y))

    mid_y = road_top_y + (road_bottom_y - road_top_y) // 2
    for x in range(0, W, 60):
        pygame.draw.rect(screen, YELLOW, (x, mid_y - 3, 40, 6))

    pygame.draw.line(screen, WHITE, (0, road_bottom_y), (W, road_bottom_y), 3)
    pygame.draw.rect(screen, (150, 150, 150), (0, road_bottom_y, W, sidewalk_py - road_bottom_y))

    slot_w = int(env.spot_length * SCALE)
    center_sx, _ = w2s(env.spot_x, env.spot_y)
    for offset in [-2, -1, 0, 1, 2, 3]:
        line_x = center_sx + offset * slot_w - slot_w // 2
        pygame.draw.line(screen, WHITE, (line_x, road_bottom_y), (line_x, sidewalk_py - 8), 2)

    pygame.draw.rect(screen, (220, 200, 160), (0, sidewalk_py, W, H - sidewalk_py))
    pygame.draw.rect(screen, (80, 60, 40), (0, sidewalk_py - 5, W, 8))

    draw_spot(screen, env.spot_x, env.spot_y, env.spot_theta, env.spot_length, env.spot_width)

    for pcx, pcy, ptheta in env.parked_cars:
        draw_car(screen, pcx, pcy, ptheta, ORANGE)

    car_color = RED if env.collision else GREEN if env.success else BLUE
    draw_car(screen, px, py, theta, car_color)

    overlap = info.get("overlap", compute_overlap(
        px, py, theta, env.car_length, env.car_width,
        env.spot_x, env.spot_y, env.spot_theta,
        env.spot_length, env.spot_width
    ))

    bar_w = int(overlap * 150)
    pygame.draw.rect(screen, DGRAY, (W - 175, H - 30, 150, 18))
    pygame.draw.rect(screen, GREEN, (W - 175, H - 30, bar_w, 18))
    pygame.draw.rect(screen, BLACK, (W - 175, H - 30, 150, 18), 1)
    screen.blit(font.render(f"Overlap: {overlap * 100:.0f}%", True, BLACK), (W - 175, H - 50))

    draw_hud(
        screen,
        font,
        episode,
        step,
        env.curriculum_phase,
        last_reward,
        episode_return,
        alpha,
        env.collision,
        env.success,
    )
    draw_graph(screen, returns, font)


# ============================================================
# 8. Training loop
# ============================================================

def run():
    pygame.init()
    pygame.display.set_caption("Parallel Parking - SAC")

    screen = pygame.display.set_mode((W, H))
    font = pygame.font.SysFont(None, 26)
    clock = pygame.time.Clock()

    env = ParkingEnv()
    agent = SAC(
        state_dim=env.state_dim,
        action_dim=env.action_dim,
        max_action=np.array([env.max_steering, env.max_accel], dtype=np.float32),
        hidden_dim=256,
        gamma=0.99,
        tau=0.005,
        lr=3e-4,
    )
    buffer = ReplayBuffer(env.state_dim, env.action_dim)

    max_episodes = 3000
    start_steps = 2500
    batch_size = 256
    render_every = 5
    updates_per_step = 1

    total_steps = 0
    returns = []
    successes = deque(maxlen=100)
    alpha_val = agent.alpha

    print("Parallel Parking - SAC")
    print("ESC = exit")
    print("Tip: set render_every = 1 if you want to watch every episode.")

    for episode in range(max_episodes):
        state = env.reset()
        episode_return = 0.0
        last_reward = 0.0
        done = False
        info = {"overlap": 0.0, "success": False, "terminal": False}
        step = 0

        show_episode = episode < 5 or episode % render_every == 0

        while not done:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    sys.exit()
                if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                    pygame.quit()
                    sys.exit()

            if total_steps < start_steps:
                action = env.guided_action(noise=0.35)
            else:
                guide_prob = max(0.05, 0.35 * (1.0 - episode / max_episodes))
                if np.random.rand() < guide_prob:
                    action = env.guided_action(noise=0.20)
                else:
                    action = agent.select_action(state)

            next_state, reward, done, info = env.step(action)
            terminal = float(info.get("terminal", False))
            buffer.add(state, action, next_state, reward, terminal)

            state = next_state
            episode_return += reward
            last_reward = reward
            total_steps += 1
            step += 1

            if total_steps >= start_steps and buffer.size >= batch_size:
                for _ in range(updates_per_step):
                    train_info = agent.train_step(buffer, batch_size)
                    alpha_val = train_info["alpha"]

            if show_episode:
                render_scene(
                    screen,
                    font,
                    env,
                    episode,
                    step,
                    last_reward,
                    episode_return,
                    alpha_val,
                    returns,
                    info,
                )
                pygame.display.flip()
                clock.tick(60)

        returns.append(episode_return)
        successes.append(float(info.get("success", False)))
        env.advance_curriculum(info.get("success", False))

        if episode % 20 == 0:
            avg20 = float(np.mean(returns[-20:]))
            sr100 = float(np.mean(successes)) if successes else 0.0
            print(
                f"Ep {episode:4d} | "
                f"Phase {env.curriculum_phase} | "
                f"Steps {step:3d} | "
                f"Return {episode_return:8.1f} | "
                f"Avg20 {avg20:8.1f} | "
                f"SR100 {sr100:5.2f} | "
                f"alpha {alpha_val:.3f} | "
                f"Buffer {buffer.size}"
            )

    pygame.quit()


if __name__ == "__main__":
    run()