"""평가 C2를 만든다 (2026-11-25 dh, `part3/평가계획.md`).

- 정답: NSMC 평가 파일(ratings_test.txt)의 깨끗한 원문(data/clean/test.txt) 중
  학습·검증·평가 A·평가 A2 어디에도 쓰지 않은 남은 문장 전체. 학습에는 한 번도 안 쓴 문장이다.
- 난독화는 학습과 같은 normal 규칙 (우리 규칙 8가지 범위 안에서 평가, 2026-11-24 팀 결정).
- C2는 모델 선택·튜닝에 쓰지 않고 최종 보고에만 쓴다.

실행 (프로젝트 루트에서): python part2/make_test_c2.py
출력: data/eval/test_c2.tsv (열: input, target, rules)
"""

import csv
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "part2"))
from obfuscate import check_pair, obfuscate  # noqa: E402


def targets(path):
    with open(path, encoding="utf-8") as f:
        return {r["target"] for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)}


def lines(path):
    return {s for s in path.read_text(encoding="utf-8").splitlines() if s.strip()}


def main():
    used = set()
    for name in ["train.tsv", "val.tsv", "test_a.tsv", "test_a2.tsv"]:
        used |= targets(ROOT / "data/pairs" / name)
    used |= lines(ROOT / "data/clean_v2/train.txt")  # 최종 모델 학습 원문
    long_run = re.compile(r"[가-힣]{11,}")  # build_dataset.py --max_run 10 과 같은 기준

    seen, src = set(), []
    for s in (ROOT / "data/clean/test.txt").read_text(encoding="utf-8").splitlines():
        if s.strip() and not long_run.search(s) and s not in used and s not in seen:
            seen.add(s)
            src.append(s)

    rng = random.Random(2027)  # A2(2026)와 다른 시드
    rows, failed = [], 0
    for s in src:
        obf, applied = obfuscate(s, rng)
        if check_pair(obf, s):
            failed += 1
            continue
        rows.append((obf, s, ",".join(applied)))

    out = ROOT / "data/eval/test_c2.tsv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write("input\ttarget\trules\n")
        for x, y, r in rows:
            f.write(f"{x}\t{y}\t{r}\n")
    print(f"후보 원문 {len(src):,}개 (학습·검증·평가A·A2와 겹치지 않음), 자동 검사 탈락 {failed:,}"
          f" -> {len(rows):,}문장 -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
