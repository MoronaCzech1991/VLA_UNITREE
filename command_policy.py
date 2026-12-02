"""Language and continuation heads fitted on examples from the assembly cell."""

import re
from collections import Counter
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch

from box_colors import box_request

WEIGHTS = Path(__file__).parent / "policies/g1_smolvla/commands.npz"
HELP = "Try walking to the white SUV, picking up a named box, delivering it, or fitting the wheel."


def terms(text):
    words = re.findall(r"[a-z]+", text.lower())
    return Counter([*words, *(" ".join(pair) for pair in pairwise(words))])


def features(text, encoder, vocabulary, idf):
    tokens = terms(text)
    bow = np.zeros(len(vocabulary), np.float32)
    for term, count in tokens.items():
        if term in vocabulary:
            i = vocabulary[term]
            bow[i] = min(2, count) * idf[i]
    bow /= max(np.linalg.norm(bow), 1e-6)
    emb = encoder.language(text)[0]
    emb = emb / torch.linalg.vector_norm(emb).clamp(min=1e-6)
    return torch.cat(
        (torch.as_tensor(bow, device=emb.device), 0.55 * emb, emb.new_tensor([0.15]))
    )


class CommandPolicy:
    def __init__(self, encoder, device, modes, path=WEIGHTS):
        self.encoder = encoder
        with np.load(path, allow_pickle=False) as w:
            self.vocab = {str(t): i for i, t in enumerate(w["terms"])}
            self.idf = w["idf"]
            self.names = w["tasks"].tolist()
            self.classifier = torch.as_tensor(w["classifier"], device=device)
            self.labels = w["modes"].tolist()
            self.transitions = torch.as_tensor(w["transitions"], device=device)
            self.starts = torch.as_tensor(w["starts"], device=device)
            self.travel = w["travel"]
            self.car_states = torch.as_tensor(w["car_states"], device=device)
            self.car_modes = torch.as_tensor(w["car_modes"], device=device)
        if len(self.labels) != modes:
            raise ValueError(
                "The live command head and motor checkpoint use different movement classes."
            )

    def entry(self, task_index, payload, state):
        weights = self.starts[task_index, payload]
        if self.names[task_index] == "car" and payload == 0:
            location = state[37:39]
            heading = state[40:49].reshape(3, 3)[:2, 0]
            cost = (self.car_states[:, :2] - location).square().sum(dim=1)
            cost += 0.12 * (self.car_states[:, 2:] - heading).square().sum(dim=1)
            weights = torch.zeros_like(weights)
            weights[self.car_modes[cost.argmin()]] = 1
        return weights

    def interpret(self, text):
        normalized, color = box_request(text.lower().strip().rstrip(".!?"))
        if re.search(
            r"\b(not|never|except|instead|unless|without|don't)\b", normalized
        ):
            return None, color
        f = features(normalized, self.encoder, self.vocab, self.idf)
        scores = f @ self.classifier
        top, indices = scores.topk(2)
        confident = (top[0] >= 0.37) & (top[0] - top[1] > 0.13)
        task = self.names[indices[0].item()] if confident.item() else None
        return (None if task == "other" else task), color
