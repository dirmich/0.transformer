# Transformer 모델 구현 Walkthrough

## 1. 개요
이 문서는 "Attention Is All You Need" 논문을 바탕으로 Transformer 모델을 PyTorch로 구현한 과정을 기록합니다.

## 2. 구현 내용

### 2.1 파일 구조
*   `transformer.py`: Transformer 모델의 핵심 모듈들이 구현된 파일.
    *   `PositionalEncoding`: 위치 정보 주입.
    *   `ScaledDotProductAttention`: Attention 메커니즘 핵심.
    *   `MultiHeadAttention`: 병렬 Attention 수행.
    *   `PositionwiseFeedForward`: FFN.
    *   `EncoderLayer`, `Encoder`: 인코더 구조.
    *   `DecoderLayer`, `Decoder`: 디코더 구조.
    *   `Transformer`: 전체 모델 조립.
*   `test_transformer.py`: 모델 동작 검증을 위한 테스트 스크립트.

### 2.2 주요 구현 포인트
*   **Positional Encoding**: 사인/코사인 함수를 사용하여 위치 정보를 생성하고 입력 임베딩에 더했습니다.
*   **Masking**:
    *   `src_mask`: 패딩 토큰을 가리기 위한 마스크.
    *   `tgt_mask`: 패딩 토큰 및 미래 정보를 가리기 위한 Look-ahead 마스크.
*   **Multi-Head Attention**: `view`와 `transpose`를 사용하여 효율적으로 헤드를 분할하고 병렬 연산을 수행했습니다.

## 3. 검증 결과

### 3.1 테스트 시나리오
*   **입력**:
    *   Source Sequence: `[batch_size=2, src_len=10]` (랜덤 정수)
    *   Target Sequence: `[batch_size=2, tgt_len=12]` (랜덤 정수)
*   **기대 출력**: `[batch_size=2, tgt_len=12, tgt_vocab_size=100]`

### 3.2 테스트 실행 결과
```
모델 실행 성공!
입력 크기: src=torch.Size([2, 10]), tgt=torch.Size([2, 12])
출력 크기: torch.Size([2, 12, 100])
출력 크기 검증 성공!
```

### 3.3 해결된 이슈
*   **차원 불일치 문제**: `MultiHeadAttention`에서 `mask`를 적용할 때 불필요한 `unsqueeze`로 인해 브로드캐스팅이 잘못되어 텐서 차원이 5차원으로 늘어나는 문제가 발생했습니다. `mask`가 이미 적절한 차원(4차원)으로 들어오므로 `unsqueeze`를 제거하여 해결했습니다.
*   **NumPy 호환성 문제**: `torch`와 `numpy` 2.x 버전 간의 호환성 문제로 인해 `numpy`를 1.26.4로 다운그레이드했습니다.

## 4. 활용 샘플: 시퀀스 역순 정렬 (Sequence Reversal)

### 4.1 개요
구현된 Transformer 모델이 실제로 패턴을 학습할 수 있는지 확인하기 위해, 입력된 숫자 시퀀스를 역순으로 정렬하는 간단한 작업을 학습시켰습니다.
*   **파일**: `sample_reverse_task.py`
*   **데이터**: 1~18 사이의 숫자로 구성된 길이 10의 랜덤 시퀀스.
*   **목표**: 입력 `[1, 2, 3]` -> 출력 `[3, 2, 1]`

### 4.2 실행 결과
500 에폭 학습 후, 모델은 입력 시퀀스를 정확하게 역순으로 예측했습니다.

```
입력 시퀀스: [17, 5, 6, 15, 16, 12, 6, 15, 5, 12]
예측 시작: 12 5 15 6 12 16 15 6 5 17 19 
```
(19는 EOS 토큰)

## 5. 결론
Transformer 모델의 기본 구조를 성공적으로 구현하고 검증했습니다. 이 코드를 기반으로 실제 데이터셋을 이용한 학습 및 추론 파이프라인을 구축할 수 있습니다.
