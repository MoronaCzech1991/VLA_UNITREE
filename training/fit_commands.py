"""Fit English command classes and task-conditioned movement transitions from G1 demonstrations."""

import argparse
from pathlib import Path

import numpy as np

from box_colors import box_request
from command_policy import WEIGHTS, features, terms
from g1_vla import BASE_ID, PROCESSOR_ID, Encoder
from training.prompts import EXAMPLES, PHRASES


def train(args):
    examples = []
    for task, phrases in PHRASES.items():
        for text in [*phrases, *EXAMPLES.get(task, ())]:
            normalized = box_request(text.lower().rstrip(".!?"))[0]
            examples.append((task, normalized))
    vocab = sorted(set.union(*(set(terms(text)) for _, text in examples)))
    indexes = {s: i for i, s in enumerate(vocab)}
    idf = np.log(
        1
        + len(examples)
        / (1 + np.sum([[v in terms(t) for v in vocab] for _, t in examples], axis=0))
    )
    tasks = list(PHRASES)
    encoder = Encoder(args.device, args.base_model, args.processor)
    x = np.stack(
        [features(text, encoder, indexes, idf).cpu().numpy() for _, text in examples]
    )
    y = np.eye(len(tasks))[[tasks.index(task) for task, _ in examples]]
    classifier = x.T @ np.linalg.solve(x @ x.T + 0.085 * np.eye(len(x)), y)

    # Align precisely with fit_g1_adapter's sorted stage vocabulary and handedness.
    traces = []
    car_samples = []
    for path in sorted(args.dataset.glob("*-*.npz")):
        with np.load(path, allow_pickle=False) as w:
            stage = w["stage"][: int(w["end"])]
            indices = np.r_[0, np.flatnonzero(stage[1:] != stage[:-1]) + 1]
            side = "L" if max(w["action"][:400, -2]) > 0.7 else "R"
            is_car = path.stem.endswith("-car")
            labels = [
                str(stage[k]) + (side if not is_car and 0 < j < 12 else "")
                for j, k in enumerate(indices)
            ]
            traces.append((is_car, side, labels))
            if is_car:
                for label, start, stop in zip(
                    labels, indices, [*indices[1:], len(stage)]
                ):
                    for row in w["state"][start:stop:20]:
                        rot = row[40:49].reshape(3, 3)
                        car_samples.append((label, [*row[37:39], rot[0, 0], rot[1, 0]]))
    modes = sorted({m for _, _, trace in traces for m in trace}) + ["done"]
    n = len(modes)
    trans = np.zeros((len(tasks), n, n), np.float32)
    starts = np.zeros(
        (len(tasks), 4, n), np.float32
    )  # empty, box in left/right hand, wheel in hands
    for is_car, side, trace in traces:
        ids = [modes.index(k) for k in trace]
        if is_car:
            samples = [("car", 0, ids)]
        else:
            start_wheel = trace.index("Walk to wheel staging")
            wheel_lift = trace.index("Lift the wheel") + 1
            samples = [
                ("bench", 0, ids[:1]),
                ("pick", 0, ids[:4]),
                ("deliver", 0, ids[:12]),
                ("full", 0, ids),
                ("wheel_find", 0, ids[start_wheel : start_wheel + 1]),
                ("wheel_pick", 0, ids[start_wheel:wheel_lift]),
                ("wheel_fit", 0, ids[start_wheel:]),
                ("wheel_fit", 3, ids[wheel_lift:]),
            ]
            hand = 1 if side == "L" else 2
            samples.extend([("deliver", hand, ids[4:12]), ("full", hand, ids[4:])])
        for task, held, seq in samples:
            t = tasks.index(task)
            starts[t, held, seq[0]] += 1
            for a, b in zip(seq, seq[1:] + [n - 1]):
                trans[t, a, b] += 1
    if not starts[tasks.index("deliver"), 1:3].any(axis=1).all():
        raise ValueError(
            "Record full pickup demonstrations for both hands and a car approach."
        )
    travel = [
        k.startswith(
            (
                "Walk ",
                "car ",
                "Turn ",
                "Enter ",
                "Stand in front",
                "Face ",
                "Line up",
                "Approach wheel on floor",
                "Step back",
                "Clear ",
                "Carry wheel",
            )
        )
        for k in modes
    ]
    np.savez_compressed(
        args.output,
        terms=vocab,
        idf=idf.astype(np.float32),
        classifier=classifier.astype(np.float32),
        tasks=tasks,
        modes=modes,
        transitions=trans,
        starts=starts,
        travel=travel,
        car_states=np.asarray([v for _, v in car_samples], np.float32),
        car_modes=np.asarray([modes.index(t) for t, _ in car_samples], np.int64),
    )
    print(
        f"Fitted {len(examples)} English examples and {len(traces)} demonstrations into {args.output}."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", type=Path)
    p.add_argument("--output", type=Path, default=WEIGHTS)
    p.add_argument("--device", default="cpu")
    p.add_argument("--base-model", default=BASE_ID)
    p.add_argument("--processor", default=PROCESSOR_ID)
    train(p.parse_args())
