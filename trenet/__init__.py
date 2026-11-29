from .trenet1 import Trenet1, Trenet1Config
from .trenet_plus import TrenetPlus, TrenetPlusConfig

ARCHS = {
    "trenet1": (Trenet1, Trenet1Config),
    "trenet_plus": (TrenetPlus, TrenetPlusConfig),
}


def build_model(cfg: dict):
    model_cls, cfg_cls = ARCHS[cfg["arch"]]
    return model_cls(cfg_cls(**cfg.get("model", {})))
