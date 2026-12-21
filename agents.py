"""Categorical policies for discrete actions. All optimizers use CPU PyTorch."""
import copy

import torch
from torch import nn
from torch.nn import functional as F


def network(inputs, outputs, actor=False):
    model = nn.Sequential(nn.Linear(inputs, 64), nn.Tanh(), nn.Linear(64, 64),
                          nn.Tanh(), nn.Linear(64, outputs))
    for layer in (model[0], model[2], model[4]):
        nn.init.orthogonal_(layer.weight, gain=1.41)
        nn.init.zeros_(layer.bias)
    nn.init.orthogonal_(model[-1].weight, gain=0.01 if actor else 1.0)
    return model


def update(loss, optimizer):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    for group in optimizer.param_groups:
        nn.utils.clip_grad_norm_(group["params"], 1.0, error_if_nonfinite=True)
    optimizer.step()


def gae(rewards, values, next_values, terminated, boundaries, gamma, lam=0.95):
    """Bootstrap time limits from the real final state, never across resets."""
    deltas = rewards + gamma * (~terminated) * next_values - values
    adv = torch.empty_like(deltas)
    running = 0.0
    for t in reversed(range(len(deltas))):
        running = deltas[t] + gamma * lam * (~boundaries[t]) * running
        adv[t] = running
    return adv, adv + values


class OnPolicy:
    """A2C takes one full-rollout gradient step. PPO reuses frozen old log probs."""
    def __init__(self, algo, inputs, actions, lr, gamma):
        self.algo, self.gamma = algo, gamma
        self.actor = network(inputs, actions, True)
        self.critic = network(inputs, 1)
        self.opt = torch.optim.Adam([{"params": self.actor.parameters()},
                                     {"params": self.critic.parameters()}], lr=lr, eps=1e-5)
        self.rollout = []

    def observe(self, data):
        self.rollout.append(data)
        ppo = self.algo == "ppo"
        if len(self.rollout) < (32 if ppo else 8):
            return
        states, actions, rewards, nxt, term, ends = map(torch.stack, zip(*self.rollout))
        self.rollout.clear()
        with torch.no_grad():
            v = self.critic(states).squeeze(-1)
            vn = self.critic(nxt).squeeze(-1)
            adv, targets = gae(rewards, v, vn, term, ends, self.gamma)
            x, a = states.flatten(0, 1), actions.reshape(-1, 1)
            old = self.actor(x).log_softmax(-1).gather(1, a).flatten()
            adv = ((adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)).flatten()
            targets = targets.flatten()
        for _ in range(4 if ppo else 1):
            for i in torch.randperm(len(x)).split(256):
                logp = self.actor(x[i]).log_softmax(-1)
                lp = logp.gather(1, a[i]).flatten()
                entropy = -(logp.exp() * logp).sum(-1).mean()
                if ppo:
                    ratio = (lp - old[i]).exp()
                    gain = torch.minimum(ratio * adv[i], ratio.clamp(0.8, 1.2) * adv[i])
                else:
                    gain = lp * adv[i]
                value_loss = F.mse_loss(self.critic(x[i]).flatten(), targets[i])
                policy_loss = -gain.mean() - 0.01 * entropy
                update(policy_loss + 0.5 * value_loss, self.opt)
        return float(policy_loss.detach()), float(value_loss.detach()), float(entropy.detach())


class Replay:
    def __init__(self, inputs, capacity=65536):
        self.cap = capacity
        self.data = [torch.empty(capacity, inputs), torch.empty(capacity, dtype=torch.long),
                     torch.empty(capacity), torch.empty(capacity, inputs),
                     torch.empty(capacity, dtype=torch.bool)]
        self.count = 0

    def add(self, transition):
        n = len(transition[0])
        idx = (torch.arange(n) + self.count) % self.cap
        for dest, src in zip(self.data, transition):
            dest[idx] = src
        self.count += n

    def sample(self, size):
        idx = torch.randint(min(self.cap, self.count), (size,))
        return tuple(field[idx] for field in self.data)


def soft_value(logp, q, alpha):
    return (logp.exp() * (q - alpha * logp)).sum(-1)


class DiscreteSAC:
    """Exact expectation over actions, twin Q critics and Polyak targets."""
    def __init__(self, inputs, actions, lr, gamma, alpha=0.1, tau=0.01):
        self.gamma, self.alpha, self.tau = gamma, alpha, tau
        self.actor = network(inputs, actions, True)
        self.q = nn.ModuleList([network(inputs, actions) for _ in range(2)])
        self.target = copy.deepcopy(self.q).requires_grad_(False)
        self.pi_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.q_opt = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.memory = Replay(inputs)

    def observe(self, data):
        self.memory.add(data[:5])
        if self.memory.count < 1024 or self.memory.count % 32:
            return
        x, a, r, nxt, term = self.memory.sample(128)
        with torch.no_grad():
            lp = self.actor(nxt).log_softmax(-1)
            minimum = torch.minimum(self.target[0](nxt), self.target[1](nxt))
            y = r + self.gamma * (~term) * soft_value(lp, minimum, self.alpha)
        q_loss = sum(F.mse_loss(q(x).gather(1, a[:, None]).flatten(), y) for q in self.q)
        update(q_loss, self.q_opt)
        with torch.no_grad():
            minimum = torch.minimum(self.q[0](x), self.q[1](x))
        lp = self.actor(x).log_softmax(-1)
        pi_loss = -soft_value(lp, minimum, self.alpha).mean()
        update(pi_loss, self.pi_opt)
        with torch.no_grad():
            for dst, src in zip(self.target.parameters(), self.q.parameters()):
                dst.lerp_(src, self.tau)
            entropy = -(lp.exp() * lp).sum(-1).mean()
        return float(pi_loss.detach()), float(q_loss.detach()), float(entropy)
