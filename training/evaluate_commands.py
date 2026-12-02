"""Check held-out English phrasing against the trained live command head."""

import argparse
from pathlib import Path

import numpy as np

from command_language import is_english_command
from command_policy import WEIGHTS, CommandPolicy
from g1_vla import ADAPTER, BASE_ID, PROCESSOR_ID, Encoder

TRIALS = [
    ("Could you grab the coral box for me?", "pick"),
    ("Please bring the turquoise box over to dispatch.", "deliver"),
    ("Put the box I'm holding on the output bench.", "deliver"),
    ("Take the blue box to dispatch, then fit the wheel on the white SUV.", "full"),
    ("Walk over to the white SUV.", "car"),
    ("Please go over to the pickup bench.", "bench"),
    ("Please locate the loose tire.", "wheel_find"),
    ("Find the tire and pick it up.", "wheel_pick"),
    ("Can you lift the loose tire?", "wheel_pick"),
    ("Attach this tire to the front axle.", "wheel_fit"),
    ("Wait here please.", "wait"),
    ("Please wash the SUV.", None),
    ("Don't pick up the red box.", None),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0", choices=("cpu", "cuda:0"))
    parser.add_argument("--base-model", default=BASE_ID)
    parser.add_argument("--processor", default=PROCESSOR_ID)
    parser.add_argument("--command-checkpoint", type=Path, default=WEIGHTS)
    args = parser.parse_args()
    encoder = Encoder(args.device, args.base_model, args.processor)
    with np.load(ADAPTER, allow_pickle=False) as w:
        head = CommandPolicy(
            encoder, args.device, len(w["goals"]), args.command_checkpoint
        )
    passed = 0
    for request, expected in TRIALS:
        task = head.interpret(request)[0] if is_english_command(request) else None
        print(f"{'PASS' if task == expected else 'FAIL'}  {request} -> {task}")
        passed += int(task == expected)
    print(f"{passed}/{len(TRIALS)} command checks passed.")
    return passed == len(TRIALS)


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
