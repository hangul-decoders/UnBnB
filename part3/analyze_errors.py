"""평가 오답을 규칙별·규칙 개수별·틀린 글자 수별로 나눠 본다 (2026-11-25 dh).

실행: python part3/analyze_errors.py data/eval/test_c2.tsv part3/평가_오류사례_final_C2.tsv models/dyn_v2_e8
"""
import csv
import math
import re
import sys
import unicodedata
from collections import Counter


def norm(s):  # evaluate.py와 같음 (torch 없이 맥에서 돌리려고 복사)
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", s)).strip()


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]

test_path, err_path, model = sys.argv[1:4]
with open(test_path, encoding="utf-8") as f:
    rows = list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))
with open(err_path, encoding="utf-8") as f:
    errs = {r["input"]: r for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE) if r["model"] == model}

n = len(rows)
ok = sum(r["input"] not in errs for r in rows)
p = ok / n
ci = 1.96 * math.sqrt(p * (1 - p) / n)
print(f"## {model}: 완전 일치 {ok:,}/{n:,} = {p:.1%} (95% 신뢰구간 ±{ci:.1%})\n")

dist = Counter()
for e in errs.values():
    d = edit_distance(norm(e["output"]), norm(e["target"]))
    dist["4+" if d >= 4 else str(d)] += 1
print("| 틀린 글자 수 | 문장 수 | 비율 |\n|---|---|---|")
for k in ["1", "2", "3", "4+"]:
    print(f"| {k} | {dist[k]:,} | {dist[k] / len(errs):.0%} |")

def table(title, key):
    tot, bad = Counter(), Counter()
    for r in rows:
        for k in key(r):
            tot[k] += 1
            bad[k] += r["input"] in errs
    print(f"\n| {title} | 문장 수 | 완전 일치율 |\n|---|---|---|")
    for k in sorted(tot, key=lambda k: (1 - bad[k] / tot[k]), reverse=True):
        print(f"| {k} | {tot[k]:,} | {1 - bad[k] / tot[k]:.1%} |")

table("포함된 규칙", lambda r: set(r["rules"].split(",")))
table("적용 규칙 수", lambda r: [len(r["rules"].split(","))])
