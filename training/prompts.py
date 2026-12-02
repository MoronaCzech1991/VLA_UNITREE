"""Language labels paired with simulated demonstrations during training."""

FULL_TASK = "Deliver the blue box, then fit the wheel on the white car."
BOX_TASK = "Deliver the blue box only."

EXAMPLES = {
    "full": (
        FULL_TASK,
        "Place the blue box at dispatch and install the wheel.",
        "Deliver the box and mount the wheel on the white car.",
        "Deliver the blue box and install the wheel on the white car.",
        "Take the turquoise box to the output bench, then mount the wheel on the car.",
    ),
    "deliver": (
        BOX_TASK,
        "Place the blue box at dispatch and stop.",
        "Carry the blue box over to the output bench.",
        "Deliver just the turquoise box.",
    ),
    "pick": (
        "Pick up the blue box.",
        "Grab the box and hold it.",
        "Lift the red box.",
        "Pick up the blue box and hold it.",
    ),
    "car": (
        "Go to the car.",
        "Walk to the white car.",
        "Go over to the white car.",
        "Walk up to the car.",
    ),
}
