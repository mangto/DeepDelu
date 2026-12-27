from pathlib import Path


from deepdelu import research
from deepdelu.utils import *
from deepdelu.engine.tensor import Tensor, no_grad
from deepdelu.engine.ahocorasick import *
from deepdelu.engine import layer
from deepdelu.engine.network import network
from deepdelu.optimizers import Adam, AdamW, SGD
from deepdelu import nn
from deepdelu.gpt import GPT, CharTokenizer
from deepdelu.vae import VAE, vae_loss
from deepdelu.diffusion import DDPM, UNet

__all__ = [
    'research'
]

######################### Complete Loading #########################

path = Path(__file__).parent.absolute()

with open(path / "greeting.txt", "r", encoding="utf8") as file:
    __greeting__ = file.read()

print(__greeting__)
