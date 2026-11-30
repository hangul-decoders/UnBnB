# UnBnB — 에어비앤비체 해독기

숙소 후기에서 한국인만 알아보도록 일부러 비틀어 쓴 한국어(에어비앤비체)를 표준 한국어로 복원한다.

| 에어비앤비체 | 기존 교정 모델 gec_kr | UnBnB (dyn_v2_e8) |
|---|---|---|
| 위치늖 쫗읂땡 빵음잉 안 되서 밤앲 씨끄러웠어요 | 위치늖 쫗땡 빵음식이 안되어서 밤새 씨끄러웠어요 | 위치는 좋은데 방음이 안 돼서 밤에 시끄러웠어요 |
| 어체 볺 영화늕 생각보따 재미업썼다 | 어체 영화적이다. 생각보따 재미있게 썼다 | 어제 본 영화는 생각보다 재미없었다 |

한국어 문법 교정 모델 [`gec_kr`](https://huggingface.co/Soyoung97/gec_kr)(KoBART 기반)은 사람의 **실수**를 고치도록 학습되어 **일부러 비튼** 글은 복원하지 못한다. UnBnB는 gec_kr의 구조(인코더·디코더)는 그대로 두고, **토크나이저와 학습 데이터를 바꿔 추가 학습**해서 에어비앤비체 복원 기능을 더했다.

## 1. 데이터셋

공개된 (에어비앤비체, 원문) 병렬 데이터가 없어서 직접 만들었다.

| 단계 | 내용 | 코드 |
|---|---|---|
| 원문 | [NSMC 네이버 영화 리뷰](https://github.com/e9t/nsmc) (CC0 1.0) | — |
| 정제 | 맞춤법이 맞는 문장만 남김 (gec_kr이 고칠 것이 없는 문장) → 학습 원문 **53,217개** | `part2/filter_clean.py`, `part2/expand_clean.py` |
| 난독화 | KOTOX 규칙을 참고한 8가지 규칙 중 2~4개를 문장마다 적용 | `part2/obfuscate.py` |
| 분할 | 원문 기준으로 학습 / 검증 / 평가를 나눠 겹치지 않게 함 | `part2/build_dataset.py`, `part2/make_test_a2.py`, `part2/make_test_c2.py` |

난독화 규칙 8가지: 받침 추가(너무 → 넘무), 연음(좋아요 → 조아요), 된소리(기대 → 끼대), 모음 대치(대박 → 데박), 받침 대치(있어요 → 잇어요), 반모음(너무 → 녀무), 초성 추가(실이 → 실리), 야민정음(명작 → 띵작)

학습에는 NSMC **학습 파일만** 쓰고, NSMC **평가 파일은 학습에 쓰지 않고** 평가용으로 남겼다.

`data/` 폴더

| 파일 | 내용 |
|---|---|
| `data/clean_v2/train.txt` | 학습 원문 53,217개 (한 줄에 한 문장) |
| `data/pairs/val.tsv` | 검증 (난독문, 원문) 2,000쌍 (학습 중 체크포인트 선택용) |
| `data/eval/test_c2.tsv` | 평가 10,819쌍 (NSMC 평가 파일, 학습에 쓰지 않은 문장) |

## 2. 구현 내용 (gec_kr에서 바꾼 것)

| 바꾼 곳 | 기존 문제 | 추가·변경한 것 | 효과 | 코드 |
|---|---|---|---|---|
| ① 토크나이저 | 어휘에 한글 음절 6,295자가 없어 난독문의 33.4%에서 글자가 `<unk>`로 사라짐 | 빠진 음절을 어휘에 추가 (30,000 → 36,295), 새 임베딩은 초성·중성이 같은 기존 음절 평균으로 시작 | `<unk>` 33.4% → 0% | `part3/extend_vocab.py` |
| ② 학습 데이터 | 난독문을 미리 만들어 고정하면 학습 문장을 외움 (과적합) | 학습할 때마다 원문을 새로 비트는 동적 난독화, 10%는 (원문, 원문) | 70.9% → 74.9% (모델 선택용 1,000문장) | `part3/train.py --dynamic` |
| ③ 추가 학습 | gec_kr은 실수 교정만 학습 | ①②로 만든 (난독문, 원문) 쌍으로 gec_kr을 추가 학습 | 완전 일치 1.7% → 78.5% | `part3/train.py` |

최종 모델 `dyn_v2_e8` 학습 설정: 학습 원문 53,217개, 에폭당 212,868쌍(원문당 4번 비틂), 8에폭, AdamW, 학습률 3e-5, 배치 64, 생성 시 빔 8·반복 벌점 1.0

## 3. 평가

학습에 한 번도 쓰지 않은 NSMC 평가 파일의 문장 10,819개를 같은 규칙으로 비튼 뒤 복원 결과를 정답과 비교했다. 코드: `part3/evaluate.py`, `part3/analyze_errors.py`

| 지표 | 기존 gec_kr | UnBnB (dyn_v2_e8) |
|---|---|---|
| 완전 일치율 | 1.7% | **78.5%** (95% 신뢰구간 ±0.8%p) |
| 글자 오류율 (CER, 낮을수록 좋음) | 28.8% | **1.6%** |
| 부정 표현 유지 (안·못·않·없·아니) | 71.3% | **99.1%** |
| 숫자 유지 | 97.6% | **99.8%** |

오답 분석
- 적용 규칙 수별 완전 일치율: 1개 87.2%, 2개 80.5%, 3개 75.6%, 4개 68.8%. 어려운 규칙은 야민정음(73.9%), 연음(74.2%)
- 틀린 문장 2,321개 중 54%는 1글자, 27%는 2글자 차이

한계: 8가지 규칙에 없는 변형(안 → 앙 등), 외국 이름·고유명사, 영화 리뷰 원문이라 숙소 단어에 약할 수 있음

## 4. 실행 방법

```bash
pip install -r requirements.txt
```

데이터 만들기와 학습

```bash
python part2/filter_clean.py        # NSMC 원본(data/raw)에서 깨끗한 원문 고르기
python part2/build_dataset.py       # 학습·검증 분할
python part2/make_test_a2.py        # 모델 선택용 세트 (평가 문장과 겹치지 않게 제외 목록으로 씀)
python part2/expand_clean.py        # 학습 원문 확장·정리 → data/clean_v2/train.txt
python part2/make_test_c2.py        # 평가 세트 (학습에 쓰지 않은 문장 10,819개)
python part3/extend_vocab.py        # gec_kr 어휘 확장 → models/gec_kr_ext
python part3/train.py --dynamic --orig_file data/clean_v2/train.txt --dyn_repeat 4 --epochs 8 --n_val_gen 2000 --name dyn_v2_e8
```

평가

```bash
python part3/evaluate.py --models gec_kr models/dyn_v2_e8 --test_a data/eval/test_c2.tsv --num_beams 8 --tag final_C2
python part3/analyze_errors.py data/eval/test_c2.tsv part3/평가_오류사례_final_C2.tsv models/dyn_v2_e8
```

데모 (학습한 모델 폴더를 `models/dyn_v2_e8`에 둔 뒤)

```bash
python part3/demo.py
```

웹 데모 (Streamlit)

```bash
pip install -r app/requirements.txt
streamlit run app/streamlit_app.py
```

`models/dyn_v2_e8`가 있으면 그것을 쓰고, 없으면 GitHub Release `model-dyn_v2_e8`에서 모델 파일 6개를 받아 sha256을 확인한 뒤 쓴다. Streamlit Community Cloud에는 Main file path를 `app/streamlit_app.py`로 두고 배포한다.

NSMC 원본(`ratings_train.txt`, `ratings_test.txt`)은 https://github.com/e9t/nsmc 에서 받아 `data/raw/`에 둔다. 학습한 모델 파일은 용량(약 0.5GB) 때문에 저장소에 넣지 않았다.

## 5. 코드 구성

| 파일 | 하는 일 |
|---|---|
| `part1/gec_utils.py` | gec_kr·학습 모델 불러오기, 배치 추론 |
| `part1/check_gec_tokenizer.py` | 토크나이저 `<unk>` 비율 확인 |
| `part2/obfuscate.py` | 난독화 규칙 8가지 (한글 자모 분해·조합) |
| `part2/filter_clean.py`, `part2/expand_clean.py` | 원문 정제·확장 |
| `part2/build_dataset.py`, `part2/make_test_a2.py`, `part2/make_test_c2.py` | 학습·검증·평가 세트 만들기 |
| `part3/extend_vocab.py` | 토크나이저 어휘 확장 |
| `part3/train.py` | 추가 학습 (동적 난독화 포함) |
| `part3/evaluate.py`, `part3/analyze_errors.py` | 평가, 오답 분석 |
| `part3/demo.py` | 데모 (직접 입력, 즉석 비틀기 후 복원) |
| `app/streamlit_app.py`, `app/unbnb_web.py` | 웹 데모 (Streamlit). 모델 내려받기·검증, ㅠㅠ·ㅋㅋ·이모지 보존, 고친 글자 표시 |
| `reference/` | 참조한 원본 코드 (아래) |

## 6. 참고 자료

| 구분 | 출처 | 라이선스 |
|---|---|---|
| 참조 코드 | https://github.com/soyoung97/Standard_Korean_GEC (ACL 2023) → `reference/Standard_Korean_GEC` | Modified MIT |
| 기준 모델 | https://huggingface.co/Soyoung97/gec_kr | — |
| 기반 모델 | https://github.com/SKT-AI/KoBART | Modified MIT |
| 원문 데이터 | https://github.com/e9t/nsmc | CC0 1.0 |
| 난독화 규칙 | https://github.com/leeyejin1231/KOTOX (arXiv 2510.10961) → `reference/KOTOX` | MIT |

`reference/` 폴더의 파일은 원본 저장소에서 필요한 부분만 옮긴 것이며, 원본 라이선스를 따른다.
