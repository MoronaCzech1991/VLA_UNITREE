"""Language labels paired with simulated demonstrations during training."""

FULL_TASK = "Deliver the blue box, then fit the wheel on the white car."
BOX_TASK = "Deliver the blue box only."

EXAMPLES = {
    "full": (
        FULL_TASK,
        "Place the blue box at dispatch and install the wheel.",
        "Deliver the box and mount the wheel on the white car.",
        "Entregue a caixa azul e monte a roda no carro branco.",
        "Pegue a caixa azul, leve até a bancada e coloque a roda no carro.",
    ),
    "deliver": (
        BOX_TASK,
        "Place the blue box at dispatch and stop.",
        "Leve a caixa azul até a bancada.",
        "Entregue apenas a caixa azul.",
    ),
    "pick": (
        "Pick up the blue box.",
        "Grab the box and hold it.",
        "Pegue a caixa.",
        "Pegue a caixa azul e segure.",
    ),
    "car": (
        "Go to the car.",
        "Walk to the white car.",
        "Vá até o carro.",
        "Ande até o carro branco.",
    ),
}
