import torch
from transformer import Transformer

def test_transformer():
    # 하이퍼파라미터 설정
    src_vocab_size = 100
    tgt_vocab_size = 100
    d_model = 512
    n_layers = 2  # 테스트를 위해 레이어 수 줄임
    n_heads = 8
    d_ff = 2048
    
    # 모델 초기화
    model = Transformer(src_vocab_size, tgt_vocab_size, d_model, n_layers, n_heads, d_ff)
    
    # 더미 데이터 생성
    batch_size = 2
    src_len = 10
    tgt_len = 12
    
    # 0은 패딩으로 가정하고 1부터 vocab_size-1 사이의 랜덤 정수 생성
    src = torch.randint(1, src_vocab_size, (batch_size, src_len))
    tgt = torch.randint(1, tgt_vocab_size, (batch_size, tgt_len))
    
    # Forward Pass
    try:
        output = model(src, tgt)
        print("모델 실행 성공!")
        print(f"입력 크기: src={src.shape}, tgt={tgt.shape}")
        print(f"출력 크기: {output.shape}")
        
        expected_shape = (batch_size, tgt_len, tgt_vocab_size)
        if output.shape == expected_shape:
            print("출력 크기 검증 성공!")
        else:
            print(f"출력 크기 검증 실패. 예상: {expected_shape}, 실제: {output.shape}")
            
    except Exception as e:
        print(f"모델 실행 중 에러 발생: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_transformer()
