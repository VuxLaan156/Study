import sys
from pathlib import Path

import torch

BASE_DIR = Path(__file__).resolve().parent.parent
TRAINING_SRC = BASE_DIR / "training" / "src"
sys.path.insert(0, str(TRAINING_SRC))

from datapreprocessing import ByteBPETokenizer, clean_text
from model import Translator
from test import translate

MODEL_DIR = TRAINING_SRC / "checkpoints"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = ByteBPETokenizer.load(MODEL_DIR / "tokenizer.json")

checkpoint = torch.load(
    MODEL_DIR / "best.pt",
    map_location="cpu",
    weights_only=True,
)

model = Translator(**checkpoint["model_config"])
state = checkpoint["model_state_dict"]

if state and all(key.startswith("module.") for key in state):
    state = {key.removeprefix("module."): value for key, value in state.items()}

model.load_state_dict(state)
model.to(device).eval()


@torch.inference_mode()
def trans(text: str) -> str:
    text = clean_text(text)
    if not text:
        raise ValueError("Input must be a nonempty English string")

    source_ids = tokenizer.encode(text) + [tokenizer.eos_id]
    prediction, ended = translate(
        model, source_ids, tokenizer, device, max_new_tokens=256
    )
    return prediction