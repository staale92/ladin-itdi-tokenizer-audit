from __future__ import annotations

import json
import os
import random
import re
import subprocess
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence

import regex as uregex
import yaml


WORD_RE = uregex.compile(r"\p{L}[\p{L}\p{M}\p{N}’'’-]*", flags=uregex.VERSION1)


def load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"YAML root must be a mapping: {path}")
    return data


def iter_jsonl(path: Path) -> Iterator[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on {path}:{line_number}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"Each JSONL row must be an object: {path}:{line_number}")
            yield obj


def write_jsonl(items: Iterable[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for item in items:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:
        pass


def to_jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, set):
        return sorted(to_jsonable(v) for v in value)
    return value


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_jsonable(obj), indent=2, ensure_ascii=False), encoding="utf-8")


_DEFAULT_DISTS = [
    "numpy",
    "pandas",
    "scikit-learn",
    "scipy",
    "matplotlib",
    "tqdm",
    "PyYAML",
    "regex",
    "transformers",
    "tokenizers",
    "huggingface-hub",
    "mwparserfromhell",
]


def package_versions(dists: Sequence[str] = _DEFAULT_DISTS) -> Dict[str, Optional[str]]:
    versions: Dict[str, Optional[str]] = {}
    for dist in dists:
        try:
            versions[dist] = metadata.version(dist)
        except metadata.PackageNotFoundError:
            versions[dist] = None
    return versions


def environment_info() -> Dict[str, Any]:
    import platform
    import sys

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "packages": package_versions(),
    }


def print_environment(prefix: str) -> Dict[str, Any]:
    env = environment_info()
    pkgs = env.get("packages", {})
    python_short = str(env.get("python", "")).split()[0]
    msg = (
        f"python {python_short}; "
        f"transformers {pkgs.get('transformers')}; "
        f"tokenizers {pkgs.get('tokenizers')}; "
        f"scikit-learn {pkgs.get('scikit-learn')}"
    )
    print(f"[{prefix}] {msg}")
    return env


def words(text: str) -> List[str]:
    return WORD_RE.findall(text)


def nonspace_char_count(text: str) -> int:
    return sum(1 for c in text if not c.isspace())


def normalize_lowercase(text: str) -> str:
    return text.lower()


def normalize_apostrophes(text: str) -> str:
    return (
        text.replace("’", "'")
        .replace("‘", "'")
        .replace("‛", "'")
        .replace("`", "'")
        .replace("´", "'")
    )


def strip_diacritics(text: str) -> str:
    normalized = unicodedata.normalize("NFD", text)
    without_marks = "".join(ch for ch in normalized if unicodedata.category(ch) != "Mn")
    return unicodedata.normalize("NFC", without_marks)


PUNCT_SPACING_RE = uregex.compile(r"(\p{P})", flags=uregex.VERSION1)


def normalize_punctuation_spacing(text: str) -> str:
    # Conservative: add spacing around punctuation, then collapse whitespace.
    text = PUNCT_SPACING_RE.sub(r" \1 ", text)
    text = uregex.sub(r"\s+", " ", text, flags=uregex.VERSION1).strip()
    return text


_DASH_CHARS = "\u2010\u2011\u2012\u2013\u2014\u2212"
_DASH_RE = re.compile(f"[{_DASH_CHARS}]")


def normalize_dashes(text: str) -> str:
    text = _DASH_RE.sub("-", text)
    text = re.sub(r"\s*-\s*", " - ", text)
    text = uregex.sub(r"\s+", " ", text, flags=uregex.VERSION1).strip()
    return text


def apply_ops(text: str, ops: Sequence[str]) -> str:
    for op in ops:
        if op == "lowercase":
            text = normalize_lowercase(text)
        elif op == "strip_diacritics":
            text = strip_diacritics(text)
        elif op == "apostrophe_normalize":
            text = normalize_apostrophes(text)
        elif op == "punctuation_spacing":
            text = normalize_punctuation_spacing(text)
        elif op == "dash_normalize":
            text = normalize_dashes(text)
        else:
            raise ValueError(f"Unknown normalization/perturbation op: {op}")
    return text


SENT_SPLIT_RE = uregex.compile(r"(?<=[.!?])\s+", flags=uregex.VERSION1)


def split_sentences(text: str) -> List[str]:
    sentences: List[str] = []
    for para in text.splitlines():
        para = para.strip()
        if not para:
            continue
        for sent in SENT_SPLIT_RE.split(para):
            sent = uregex.sub(r"\s+", " ", sent, flags=uregex.VERSION1).strip()
            if sent:
                sentences.append(sent)
    return sentences


def command_exists(command: str) -> bool:
    try:
        subprocess.run(
            [command, "--help"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        return True
    except OSError:
        return False


def run_checked(command: List[str], cwd: Optional[Path] = None) -> None:
    result = subprocess.run(command, cwd=str(cwd) if cwd else None)
    if result.returncode != 0:
        raise RuntimeError(f"Command failed ({result.returncode}): {' '.join(command)}")


def token_visible_length(token: str) -> int:
    if token.startswith("##"):
        token = token[2:]
    if token.startswith("▁") or token.startswith("Ġ"):
        token = token[1:]
    if re.fullmatch(r"<0x[0-9A-Fa-f]{2}>", token):
        return 1
    return len(token)


@dataclass
class ReservoirSampler:
    k: int
    seed: int

    def __post_init__(self) -> None:
        self._rng = random.Random(self.seed)
        self._n_seen = 0
        self.items: List[Any] = []

    def add(self, item: Any) -> None:
        self._n_seen += 1
        if self.k <= 0:
            return
        if len(self.items) < self.k:
            self.items.append(item)
            return
        j = self._rng.randrange(self._n_seen)
        if j < self.k:
            self.items[j] = item


def parse_csv_list(value: str) -> List[str]:
    return [x.strip() for x in value.split(",") if x.strip()]
