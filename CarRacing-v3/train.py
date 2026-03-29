"""
PPO training script for CarRacing-v3.
Run on your GPU machine:  python train.py
Produces:  carracing_ppo.pt
"""
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from xxx import make_env, ActorCritic

# ─── Hyperparameters ─────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else
                       ("mps" if torch.backends.mps.is_available() else "cpu"))

NUM_ENVS = 8           # parallel environments
TOTAL_STEPS = 4_000_000
ROLLOUT_LEN = 256      # steps per env per rollout
EPOCHS = 10            # PPO epochs per update
MINI_BATCH = 256
GAMMA = 0.99
GAE_LAMBDA = 0.95
CLIP_EPS = 0.2
VF_COEF = 0.5
ENT_COEF = 0.01
MAX_GRAD_NORM = 0.5
LR = 2.5e-4

SAVE_EVERY = 50        # save checkpoint every N updates
SAVE_PATH = "carracing_ppo.pt"


# ─── Vectorised environment helper ───────────────────────────
class VecEnv:
    """Simple synchronous vectorised wrapper (no subprocess overhead)."""
    def __init__(self, n):
        self.envs = [make_env() for _ in range(n)]
        self.n = n

    def reset(self):
        obs_list = []
        for env in self.envs:
            obs, _ = env.reset()
            obs_list.append(obs)
        return np.stack(obs_list)  # (n, 4, 84, 84)

    def step(self, actions):
        obs_list, rew_list, done_list = [], [], []
        for i, env in enumerate(self.envs):
            obs, r, terminated, truncated, info = env.step(actions[i])
            done = terminated or truncated
            if done:
                obs, _ = env.reset()
            obs_list.append(obs)
            rew_list.append(r)
            done_list.append(done)
        return np.stack(obs_list), np.array(rew_list), np.array(done_list)

    def close(self):
        for env in self.envs:
            env.close()


# ─── Action mapping helpers ──────────────────────────────────
def action_01_to_env(a01):
    """Convert (N, 3) in [0,1] to env actions."""
    actions = np.zeros_like(a01)
    actions[:, 0] = a01[:, 0] * 2.0 - 1.0  # steer [-1,1]
    actions[:, 1] = a01[:, 1]               # gas   [0,1]
    actions[:, 2] = a01[:, 2]               # brake [0,1]
    return actions


# ─── Main training loop ─────────────────────────────────────
def train():
    print(f"Device: {DEVICE}")
    vec = VecEnv(NUM_ENVS)
    model = ActorCritic(in_channels=4).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR, eps=1e-5)

    obs = vec.reset()  # (N, 4, 84, 84)
    num_updates = TOTAL_STEPS // (NUM_ENVS * ROLLOUT_LEN)
    global_step = 0
    best_eval = -float("inf")
    ep_returns = []
    running_return = np.zeros(NUM_ENVS)

    print(f"Total updates: {num_updates}, steps/update: {NUM_ENVS * ROLLOUT_LEN}")

    for update in range(1, num_updates + 1):
        t0 = time.time()
        # ── Collect rollout ──────────────────────────────────
        b_obs, b_act, b_logp, b_val, b_rew, b_done = [], [], [], [], [], []

        for _ in range(ROLLOUT_LEN):
            obs_t = torch.from_numpy(obs).float().to(DEVICE)
            with torch.no_grad():
                action_01, logp, val = model.act_stochastic(obs_t)
            action_01_np = action_01.cpu().numpy()
            env_actions = action_01_to_env(action_01_np)

            next_obs, rewards, dones = vec.step(env_actions)

            b_obs.append(obs)
            b_act.append(action_01_np)
            b_logp.append(logp.cpu().numpy())
            b_val.append(val.cpu().numpy())
            b_rew.append(rewards)
            b_done.append(dones)

            running_return += rewards
            for i in range(NUM_ENVS):
                if dones[i]:
                    ep_returns.append(running_return[i])
                    running_return[i] = 0.0

            obs = next_obs
            global_step += NUM_ENVS

        # ── Compute GAE ──────────────────────────────────────
        b_obs = np.array(b_obs)     # (T, N, 4, 84, 84)
        b_act = np.array(b_act)     # (T, N, 3)
        b_logp = np.array(b_logp)   # (T, N)
        b_val = np.array(b_val)     # (T, N)
        b_rew = np.array(b_rew)     # (T, N)
        b_done = np.array(b_done)   # (T, N)

        with torch.no_grad():
            last_val = model(torch.from_numpy(obs).float().to(DEVICE))[2].squeeze(-1).cpu().numpy()

        advantages = np.zeros_like(b_rew)
        lastgae = 0.0
        for t in reversed(range(ROLLOUT_LEN)):
            if t == ROLLOUT_LEN - 1:
                next_val = last_val
                next_nonterminal = 1.0 - b_done[t]
            else:
                next_val = b_val[t + 1]
                next_nonterminal = 1.0 - b_done[t]
            delta = b_rew[t] + GAMMA * next_val * next_nonterminal - b_val[t]
            advantages[t] = lastgae = delta + GAMMA * GAE_LAMBDA * next_nonterminal * lastgae

        returns = advantages + b_val

        # Flatten (T, N, ...) → (T*N, ...)
        T, N = ROLLOUT_LEN, NUM_ENVS
        flat = lambda x: torch.from_numpy(x.reshape(-1, *x.shape[2:])).float().to(DEVICE)
        f_obs = flat(b_obs)
        f_act = flat(b_act)
        f_logp = flat(b_logp.reshape(T, N, 1)[..., 0:1]).squeeze(-1)
        f_val = flat(b_val.reshape(T, N, 1)[..., 0:1]).squeeze(-1)
        f_adv = flat(advantages.reshape(T, N, 1)[..., 0:1]).squeeze(-1)
        f_ret = flat(returns.reshape(T, N, 1)[..., 0:1]).squeeze(-1)
        f_logp = torch.from_numpy(b_logp.reshape(-1)).float().to(DEVICE)
        f_adv = torch.from_numpy(advantages.reshape(-1)).float().to(DEVICE)
        f_ret = torch.from_numpy(returns.reshape(-1)).float().to(DEVICE)

        # ── PPO update ───────────────────────────────────────
        batch_size = T * N
        inds = np.arange(batch_size)
        pg_losses, v_losses, ent_losses = [], [], []

        for _ in range(EPOCHS):
            np.random.shuffle(inds)
            for start in range(0, batch_size, MINI_BATCH):
                end = start + MINI_BATCH
                mb = inds[start:end]

                new_logp, entropy, new_val = model.evaluate_actions(f_obs[mb], f_act[mb])
                ratio = (new_logp - f_logp[mb]).exp()
                mb_adv = f_adv[mb]
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                # Clipped surrogate
                pg1 = -mb_adv * ratio
                pg2 = -mb_adv * ratio.clamp(1.0 - CLIP_EPS, 1.0 + CLIP_EPS)
                pg_loss = torch.max(pg1, pg2).mean()

                # Value loss (clipped)
                v_loss = 0.5 * ((new_val - f_ret[mb]) ** 2).mean()

                ent_loss = -entropy.mean()

                loss = pg_loss + VF_COEF * v_loss + ENT_COEF * ent_loss

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
                optimizer.step()

                pg_losses.append(pg_loss.item())
                v_losses.append(v_loss.item())
                ent_losses.append(ent_loss.item())

        # ── Logging ──────────────────────────────────────────
        fps = int(NUM_ENVS * ROLLOUT_LEN / (time.time() - t0))
        mean_ret = np.mean(ep_returns[-20:]) if ep_returns else 0.0
        print(f"Update {update}/{num_updates} | step {global_step:>8d} | "
              f"fps {fps:>5d} | mean_ret {mean_ret:>8.1f} | "
              f"pg {np.mean(pg_losses):.4f} | vf {np.mean(v_losses):.4f} | "
              f"ent {np.mean(ent_losses):.4f}")

        # ── Save ─────────────────────────────────────────────
        if update % SAVE_EVERY == 0 or update == num_updates:
            torch.save(model.state_dict(), SAVE_PATH)
            print(f"  → Saved {SAVE_PATH}")
            if mean_ret > best_eval:
                best_eval = mean_ret
                torch.save(model.state_dict(), "carracing_ppo_best.pt")
                print(f"  → New best: {best_eval:.1f}")

    vec.close()
    print("Training complete.")


if __name__ == "__main__":
    train()
