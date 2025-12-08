# PTV 사용자 데이터 시뮬레이션 및 LightGBM 모델

이 프로젝트는 에이전트 기반 시뮬레이션(Agent-Based Simulation)으로 사용자 데이터를 생성하고, LightGBM 모델을 이용하여 **retention, membership, revenue**를 예측하는 것을 목표로 합니다.

## 📂 파일 구조

- `main.py` : 시뮬레이션 실행 및 모델 학습 호출
- `predict.py` : LightGBM 모델 학습 및 평가 기능
- `requirements.txt` : 필요한 Python 패키지 목록
- `whole_ltv_seg_1month` : 1개월 값으로 6개월 후 추정
- `*.png` : 학습 결과 분포 시각화 이미지
- `README.md` : 프로젝트 소개 및 사용법

## ⚙️ 사용법

1. 필요한 패키지 설치:
```bash
pip install -r requirements.txt