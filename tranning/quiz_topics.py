"""出題程式共用：依主題名稱挑出對應的題目產生器。"""
import random
from collections.abc import Callable, Mapping


def pick_topic(generators: Mapping[str, Callable[..., dict]], topic: str | None,
               rng: random.Random) -> Callable[..., dict]:
    """topic 是 None 或 "random" 時隨機挑一種；不認得的主題丟 ValueError 並列出可用選項。"""
    if topic in (None, "random"):
        topic = rng.choice(list(generators))
    if topic not in generators:
        raise ValueError(f"未知主題：{topic!r}，可用選項：{', '.join(generators)}, random")
    return generators[topic]
