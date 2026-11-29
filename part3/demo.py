"""에어비앤비체 해독기 현장 데모 (2026-11-29 dh).

Python IDLE에서 이 파일을 열고 F5(Run Module)로 실행한다. 터미널이면: python part3/demo.py

메뉴
  1) 에어비앤비체 직접 입력 -> 복원
  2) 원문 입력 -> 우리 규칙 8가지로 즉석에서 비틀기 -> 복원 -> 정답과 비교
     (청중이 불러 준 문장으로 "학습에 없던 새 문장도 복원한다"를 보여 주는 용도)
  3) 준비해 둔 예시 문장 차례로 보기
  q) 종료

준비
  - pip install torch transformers
  - 서버의 ~/UnBnB/models/dyn_v2_e8 폴더를 이 프로젝트의 models/dyn_v2_e8 로 복사 (models/는 git 제외)
  - COMPARE_GEC = True 이면 기존 gec_kr(허깅페이스에서 자동 다운로드)도 같이 띄워 비교한다
"""

import random
import re
import sys
import time
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "part1"))
sys.path.insert(0, str(ROOT / "part2"))
from obfuscate import obfuscate  # noqa: E402  (순수 파이썬, torch 불필요)

# ---- 설정 ----
MODEL_DIR = ROOT / "models" / "dyn_v2_e8"   # 최종 모델 (rule.md)
COMPARE_GEC = True                          # 기존 gec_kr 결과도 같이 보여 주기
SEED = None                                 # 모드 2 비틀기: None이면 매번 다르게
EXAMPLE_SEED = 2027                         # 모드 3 예시: 고정해서 리허설과 같은 결과가 나오게

# 최종 모델 생성 설정 (rule.md: 빔 8, 반복 벌점 1.0) / gec_kr은 README 설정 (빔 4, 반복 벌점 2.0)
OURS_GEN = dict(num_beams=8, repetition_penalty=1.0)
GEC_GEN = dict(num_beams=4, repetition_penalty=2.0)

# 모드 3 예시: 팀이 직접 쓴 숙소 후기 문장 (학습 데이터인 영화 리뷰와 다른 분야)
EXAMPLES = [
    "숙소가 너무 깨끗했고 주인 분들도 친절했어요",
    "위치는 좋은데 방음이 안 돼서 밤에 시끄러웠어요",
    "화장실에 머리카락이 있어서 별로였습니다",
    "역에서 걸어서 5분이라 정말 편했어요",
    "사진이랑 너무 달라서 다시는 안 갈 것 같아요",
]


def norm(s):
    """evaluate.py와 같은 비교 기준 (NFKC, 공백 정리)."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", s)).strip()


def pick_device():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_models():
    if not MODEL_DIR.exists():
        sys.exit(f"[오류] 모델 폴더가 없습니다: {MODEL_DIR}\n"
                 "서버의 ~/UnBnB/models/dyn_v2_e8 를 여기로 복사해 주세요.")
    try:
        from gec_utils import MODEL_NAME, load
    except ImportError:
        sys.exit("[오류] torch / transformers 가 없습니다. pip install torch transformers")

    device = pick_device()
    print(f"모델 불러오는 중... (장치: {device})")
    t = time.time()
    models = {"ours": load(str(MODEL_DIR), device)}
    if COMPARE_GEC:
        try:
            models["gec"] = load(MODEL_NAME, device)
        except Exception as e:  # 인터넷이 없으면 비교 없이 진행
            print(f"[알림] gec_kr을 불러오지 못해 비교 없이 진행합니다: {e}")
    restore(models, "준비")  # 첫 생성이 느려서(약 6초) 미리 한 번 돌려 둔다
    print(f"준비 완료 ({time.time() - t:.1f}초)\n")
    return models


def restore(models, text):
    from gec_utils import correct
    out = {}
    t = time.time()
    out["ours"] = correct([text], *models["ours"], **OURS_GEN)[0]
    out["sec"] = time.time() - t
    if "gec" in models:
        out["gec"] = correct([text], *models["gec"], **GEC_GEN)[0]
    return {k: norm(v) if isinstance(v, str) else v for k, v in out.items()}  # gec_kr 출력의 줄바꿈 정리


def show(models, obf, target=None, rules=None):
    if rules:
        print(f"  적용 규칙     : {', '.join(rules)}")
    print(f"  에어비앤비체  : {obf}")
    r = restore(models, obf)
    if "gec" in r:
        mark = "" if target is None else ("  ✅" if norm(r["gec"]) == norm(target) else "  ❌")
        print(f"  기존 gec_kr   : {r['gec']}{mark}")
    mark = "" if target is None else ("  ✅ 정답과 일치" if norm(r["ours"]) == norm(target) else "  ❌ 정답과 다름")
    print(f"  ★ 우리 모델   : {r['ours']}{mark}   ({r['sec']:.1f}초)")
    if target is not None:
        print(f"  원래 문장     : {target}")
    print()


def main():
    rng = random.Random(SEED)
    print("=" * 56)
    print("  에어비앤비체 해독기 UnBnB  (최종 모델 dyn_v2_e8)")
    print("=" * 56)
    models = load_models()

    while True:
        print("1) 에어비앤비체 직접 입력   2) 원문 넣고 즉석에서 비틀기")
        print("3) 준비한 예시 보기         q) 종료")
        cmd = input("> ").strip().lower()
        print()
        if cmd in ("q", "quit", "exit", "종료"):
            break
        if cmd == "1":
            text = input("에어비앤비체 입력: ").strip()
            if text:
                show(models, text)
        elif cmd == "2":
            text = input("원문 입력: ").strip()
            if text:
                obf, rules = obfuscate(text, rng)
                show(models, obf, target=text, rules=rules)
        elif cmd == "3":
            ex_rng = random.Random(EXAMPLE_SEED)
            for s in EXAMPLES:
                obf, rules = obfuscate(s, ex_rng)
                show(models, obf, target=s, rules=rules)
                if input("(Enter: 다음, q: 메뉴로) ").strip().lower() == "q":
                    break
                print()
        else:
            print("1, 2, 3, q 중에서 골라 주세요.\n")
    print("데모를 마칩니다.")


if __name__ == "__main__":
    main()
