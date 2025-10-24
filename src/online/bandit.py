# src/online/bandit.py
from __future__ import annotations
import json, os, random
from typing import List, Dict

class AlphaBandit:
    """Epsilon-greedy bandit for tuning hybrid alpha in [0,1]."""
    def __init__(self, alphas: List[float] | None = None, epsilon: float = 0.1):
        self.alphas = alphas or [0.0, 0.25, 0.5, 0.75, 1.0]
        self.epsilon = epsilon
        self.rewards: Dict[float, float] = {a: 0.0 for a in self.alphas}
        self.counts: Dict[float, int] = {a: 0 for a in self.alphas}

    def select(self) -> float:
        if random.random() < self.epsilon:
            return random.choice(self.alphas)
        avg = {a: (self.rewards[a] / self.counts[a]) if self.counts[a] > 0 else 0.0 for a in self.alphas}
        return max(self.alphas, key=lambda a: avg[a])

    def update(self, alpha: float, click_reward: float):
        self.rewards[alpha] += float(click_reward)
        self.counts[alpha] += 1

    def to_dict(self):
        return {"alphas": self.alphas, "epsilon": self.epsilon, "rewards": self.rewards, "counts": self.counts}

    @classmethod
    def from_dict(cls, d):
        obj = cls(d.get("alphas"), d.get("epsilon", 0.1))
        obj.rewards = {float(k): float(v) for k, v in d.get("rewards", {}).items()}
        obj.counts = {float(k): int(v) for k, v in d.get("counts", {}).items()}
        return obj

    def save(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f)

    @classmethod
    def load(cls, path: str):
        if not os.path.exists(path):
            return cls()
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))
