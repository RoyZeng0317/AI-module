"""讀 tranning/characters/*.json 人物卡；桌面 GUI、CLI、網頁後端共用。"""
import json
from pathlib import Path


def load_character_cards(folder: Path) -> list[dict]:
    """依檔名順序回傳有 name 的人物卡；壞掉或讀不到的檔案略過。"""
    if not folder.exists():
        return []
    cards = []
    for path in sorted(folder.glob("*.json")):
        try:
            card = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if card.get("name"):
            cards.append(card)
    return cards


def character_names(folder: Path) -> list[str]:
    """人物卡的 name 清單，照名字排序。"""
    return sorted(card["name"] for card in load_character_cards(folder))
