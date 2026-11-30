"""UnBnB 웹 데모 공용 로직: 모델 준비(내려받기·검증), 복원(전후처리), 고친 글자 표시.

생성은 평가와 같은 코드(part1/gec_utils.correct)와 설정을 쓴다:
  UnBnB 빔 8·repetition_penalty 1.0, 기존 gec_kr 빔 4·2.0 (part3/evaluate.py).
"""

import difflib
import hashlib
import os
import random
import re
import sys
import threading
import time
import unicodedata
import urllib.request
from collections import OrderedDict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "part1"))
sys.path.insert(0, str(ROOT / "part2"))

from obfuscate import obfuscate  # noqa: E402  (순수 파이썬)

# ---- 모델 위치 ----
# 1) 환경변수 UNBNB_MODEL_DIR  2) 저장소의 models/dyn_v2_e8 (README 대로 둔 경우)
# 3) 둘 다 없으면 GitHub Release 에서 내려받아 캐시에 둔다 (Streamlit Cloud)
MODEL_NAME = "dyn_v2_e8"
RELEASE_URL = os.environ.get(
    "UNBNB_MODEL_URL", "https://github.com/hangul-decoders/UnBnB/releases/download/model-dyn_v2_e8"
)
CACHE_DIR = Path(os.environ.get("UNBNB_CACHE", Path.home() / ".cache" / "unbnb")) / MODEL_NAME
# 서버(학습 서버 models/dyn_v2_e8)에서 잰 값. 내려받은 파일이 이것과 다르면 멈춘다.
MODEL_FILES = {
    "config.json": "8a78c82049ce9fe232c2415f19eac32359f4d70de82292b804263d6411f4f43c",
    "generation_config.json": "227e135c70b5bbedeb37298198a0fe7abc41b72517d416695685c94a15ff1e2a",
    "model.safetensors": "e4389b59cf89acf4d6c1225641459a21cda8d5441f4766b5fcdbcec04b718365",
    "special_tokens_map.json": "72e39f19b03b1f0c7b38a08fd360614f09c7305115a974bb357ef5b7cefa4b63",
    "tokenizer_config.json": "046653fd001e65a0dc578e881600f9038398aad55473bc048e377b398ace1258",
    "tokenizer.json": "fe9fcf7b2e769f1daf38521832e1b9d0e35f8022adf30ce8ddd27a21126374cc",
}
BASE_NAME = "Soyoung97/gec_kr"  # 비교용 기존 모델 (허깅페이스에서 자동으로 받는다)

GEN_FINAL = dict(num_beams=8, repetition_penalty=1.0)
GEN_BASE = dict(num_beams=4, repetition_penalty=2.0)
MAX_CHARS = 500
MAX_TOKENS = 100  # 한 번에 모델에 넣는 길이. 넘으면 문장·어절 단위로 나눈다 (생성 max_length=128)


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_model():
    """모델 폴더 경로를 돌려준다. 없으면 Release 에서 받아 sha256 을 맞춰 본다."""
    for cand in (os.environ.get("UNBNB_MODEL_DIR"), ROOT / "models" / MODEL_NAME):
        if cand and all((Path(cand) / f).is_file() for f in MODEL_FILES):
            return Path(cand)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for name, want in MODEL_FILES.items():
        dst = CACHE_DIR / name
        if dst.is_file() and _sha256(dst) == want:
            continue
        url = f"{RELEASE_URL}/{name}"
        tmp = dst.with_suffix(dst.suffix + ".part")
        try:
            with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
        except Exception as e:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"모델 파일을 못 받았어요: {url} ({e})") from e
        got = _sha256(tmp)
        if got != want:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"내려받은 {name} 이 원본과 달라요 (sha256 {got[:12]}… ≠ {want[:12]}…)")
        tmp.replace(dst)
    return CACHE_DIR


# ---- 전후처리 ----
# 모델에 넣지 않고 그대로 두는 글자 = 한글 음절, ASCII(^ 제외), 공백, 흔한 문장부호가 아닌 것.
# 난독화는 한글 음절만 바꾸므로(part2/obfuscate.check_pair) 이 글자들은 고칠 필요가 없다.
# 실측(2026-11-30, dyn_v2_e8): 'ㅠㅠ'·'^^' 는 사라지고, 'ㅋㅋㅋ' 는 'ᄏᄏᄏ'(U+110F)가 되고, '😀' 는 '헐'이 된다.
# 평가셋 정답에는 이런 글자가 든 문장이 0개라 평가 수치에는 안 잡힌 문제다.
PROTECTED = re.compile(r"[^가-힣\x20-\x5D\x5F-\x7E\s…·“”‘’]+")
HANGUL = re.compile(r"[가-힣]")
SENT_END = re.compile(r"(?<=[.!?…])\s+")
CHO_FIX = str.maketrans({chr(0x1100 + i): c for i, c in enumerate("ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ")})


class Engine:
    """모델 하나 + 결과 캐시. 여러 사용자가 동시에 불러도 생성은 한 번에 하나씩."""

    def __init__(self, model_ref, gen):
        import torch
        from gec_utils import correct, load
        from transformers.utils import logging as hf_logging

        hf_logging.set_verbosity_error()  # config.json 의 num_labels 경고 숨김 (동작과 무관)
        torch.set_num_threads(min(4, os.cpu_count() or 1))
        self._correct = correct
        self.tok, self.model, self.device = load(str(model_ref), device="cpu")
        self.gen = gen
        self.lock = threading.Lock()
        self.cache = OrderedDict()

    def ntok(self, s):
        return len(self.tok.encode(s))

    def run(self, texts):
        todo = [t for t in dict.fromkeys(texts) if t not in self.cache]
        if todo:
            with self.lock:
                outs = self._correct(todo, self.tok, self.model, self.device, **self.gen)
            for t, o in zip(todo, outs):
                self.cache[t] = o.translate(CHO_FIX)
                if len(self.cache) > 5000:
                    self.cache.popitem(last=False)
        return [self.cache[t] for t in texts]


class _Piece(str):
    """모델에 넣을 조각 표시용."""


def _split_long(text, eng):
    if eng.ntok(text) <= MAX_TOKENS:
        return [text]
    units = SENT_END.split(text)
    if len(units) == 1:
        units = text.split(" ")
    out, cur = [], ""
    for u in units:
        cand = f"{cur} {u}" if cur else u
        if cur and eng.ntok(cand) > MAX_TOKENS:
            out.append(cur)
            cur = u
        else:
            cur = cand
    return out + ([cur] if cur else [])


def _plan(text, eng):
    parts = []

    def add_text(seg):
        core = seg.strip()
        if not core or not HANGUL.search(core):
            parts.append(seg)
            return
        parts.append(seg[: len(seg) - len(seg.lstrip())])
        for j, p in enumerate(_split_long(core, eng)):
            if j:
                parts.append(" ")
            parts.append(_Piece(p))
        parts.append(seg[len(seg.rstrip()):])

    for i, line in enumerate(text.split("\n")):
        if i:
            parts.append("\n")
        pos = 0
        for m in PROTECTED.finditer(line):
            add_text(line[pos:m.start()])
            parts.append(m.group())
            pos = m.end()
        add_text(line[pos:])
    return parts


def restore(text, eng):
    """(복원문, 고친 글자 표시용 조각 [[글자, 바뀜여부], ...], 걸린 초)."""
    text = unicodedata.normalize("NFC", text)[:MAX_CHARS]
    t = time.perf_counter()
    parts = _plan(text, eng)
    pieces = [p for p in parts if isinstance(p, _Piece)]
    outs = iter(eng.run(pieces)) if pieces else iter(())
    out = "".join(next(outs) if isinstance(p, _Piece) else p for p in parts)
    return out, spans(text, out), time.perf_counter() - t


def spans(src, out):
    sm = difflib.SequenceMatcher(None, src, out, autojunk=False)
    return [[out[j1:j2], op != "equal"] for op, _, _, j1, j2 in sm.get_opcodes() if j2 > j1]


def obfuscate_text(text, level="normal"):
    """보통 문장을 우리 난독화 규칙(part2/obfuscate.py)으로 비튼다. (비튼 문장, 쓴 규칙들)."""
    text = unicodedata.normalize("NFC", text)[:MAX_CHARS]
    rng = random.Random()
    lines, rules = [], []
    for line in text.split("\n"):
        if HANGUL.search(line):
            obf, applied = obfuscate(line, rng, level=level)
            lines.append(obf)
            rules += [r for r in applied if r not in rules]
        else:
            lines.append(line)
    return "\n".join(lines), rules
