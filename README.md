#Parallel Parking with Reinforcement Learning

A simulation where a car learns to parallel park from scratch using **Soft Actor-Critic (SAC)** — a state-of-the-art deep reinforcement learning algorithm. Built entirely from scratch in Python with real car physics, curriculum learning, and a live pygame visualisation.

---

## Demo

The agent starts by barely knowing how to move. Over thousands of episodes it learns to execute a full reverse parallel parking manoeuvre into a tight spot flanked by two parked cars.

- **Blue** — agent driving normally  
- **Red** — collision  
- **Green** — successfully parked  

---

## How It Works

### Environment (`ParkingEnv`)
The environment defines the world: a fixed parking spot flanked by two static cars and a curb below. Each step the agent receives an **11-dimensional observation** (position, heading, speed, distance to spot — all normalised) and a reward signal that guides learning.

**Curriculum Learning** is the centrepiece of the environment design. Rather than starting with the full hard problem, the agent is trained through 5 progressively harder phases:

| Phase | Starting distance | Challenge |
|-------|------------------|-----------|
| 0 | ~0m (almost inside the spot) | Learn what success looks like |
| 1 | ~0.5m offset | Small corrective movements |
| 2 | 1.4 – 4.2m away | Begin lining up |
| 3 | 5.5 – 9.5m away | Full approach required |
| 4 | 8 – 13m away | Complete parallel parking manoeuvre |

The agent only advances to the next phase once it achieves a **≥ 70% success rate** over the last 25 episodes.

**Success** requires all four conditions simultaneously:
- ≥ 80% of the car overlapping the parking spot
- Centre within 0.95m of the spot centre
- Heading within ~12.6° of horizontal
- Speed below 0.35 m/s

**Reward function** combines multiple shaped signals:
- `+8×` potential progress toward the spot each step
- `+20×` increase in overlap with the parking box
- Bonuses for being inside the spot and aligned simultaneously
- `−120` for collision with a parked car or the curb
- `+1,000` for a successful park (the dominant signal)

### Physics
Car dynamics are modelled using the **kinematic bicycle model** and integrated with **4th-order Runge-Kutta (RK4)** — giving accurate, smooth motion at 0.1s time steps without the drift of simpler Euler integration. Collision detection uses the **Separating Axis Theorem (SAT)** on oriented bounding boxes.

### Algorithm — Soft Actor-Critic (SAC)
SAC is an off-policy actor-critic algorithm that maximises both reward *and* entropy (exploration). Key components:

- **Stochastic actor** — Gaussian policy with tanh squashing
- **Double Q-critics** — reduces overestimation bias
- **Automatic entropy tuning** — `alpha` adapts throughout training, no manual schedule needed
- **Replay buffer** — 200,000 transitions, uniform random sampling

Training is bootstrapped with a **guided heuristic controller** during the first 2,500 steps and blended in at a decaying rate throughout training, giving the agent a meaningful starting signal rather than pure random exploration.

---

## Project Structure

```
├── parking_sac.py       # Everything: environment, physics, SAC, visualisation, training loop
```

---

## Requirements

```
numpy
pygame
torch
```

Install with:
```bash
pip install numpy pygame torch
```

---

## Run

```bash
python parking_sac.py
```

Press `ESC` to exit. The pygame window shows a live view of the current episode, a HUD with training stats, and a rolling return graph in the corner.

---

## Built By

Group university project — 5-person team.

| Component | Description |
|-----------|-------------|
| Environment & curriculum | Parking scene, reward shaping, curriculum phases |
| Car physics | Bicycle model, RK4 integration, collision geometry |
| SAC algorithm | Actor, critics, replay buffer, entropy tuning |
| Visualisation | Pygame renderer, HUD, return graph |
| Training loop | Episode management, guided exploration, logging |

---

## Key Results

- Agent reliably parks in phases 0–3 after sufficient training
- Phase 4 (hardest) reaches ~50% success rate — expected given the tight starting corridor and full manoeuvre required
- Curriculum learning is critical: training on phase 4 from scratch fails to converge

---

## References

- Haarnoja et al. (2018) — [Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning](https://arxiv.org/abs/1801.01290)
- Kinematic bicycle model — standard vehicle dynamics model for low-speed manoeuvring
- Separating Axis Theorem — Gottschalk et al.
