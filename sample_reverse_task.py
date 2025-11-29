import torch
import torch.nn as nn
import torch.optim as optim
from transformer import Transformer
import random

def make_data(batch_size, seq_len, vocab_size):
    """
    랜덤한 숫자 시퀀스를 생성하고, 이를 역순으로 뒤집은 타겟 데이터를 생성합니다.
    """
    # 1부터 vocab_size-1 사이의 숫자로 구성된 랜덤 시퀀스 생성 (0은 패딩용으로 남겨둠)
    # 실제 데이터 범위: 1 ~ (vocab_size - 2)
    # SOS/EOS 토큰: vocab_size - 1
    
    data_range = vocab_size - 2
    sos_eos_token = vocab_size - 1
    
    src = torch.randint(1, data_range, (batch_size, seq_len))
    
    # 타겟은 소스를 역순으로 뒤집음
    tgt_seq = torch.flip(src, dims=[1])
    
    # 디코더 입력용 (SOS + seq)
    tgt_input = torch.cat([torch.full((batch_size, 1), sos_eos_token), tgt_seq], dim=1)
    
    # 디코더 정답용 (seq + EOS)
    tgt_output = torch.cat([tgt_seq, torch.full((batch_size, 1), sos_eos_token)], dim=1)
    
    return src, tgt_input, tgt_output

def train_model():
    # 하이퍼파라미터
    vocab_size = 20  # 0: Pad, 1~18: 숫자, 19: SOS/EOS
    d_model = 128
    n_layers = 2
    n_heads = 4
    d_ff = 256
    batch_size = 64
    seq_len = 10
    n_epochs = 500
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"사용 장치: {device}")
    
    # 모델 초기화
    model = Transformer(vocab_size, vocab_size, d_model, n_layers, n_heads, d_ff).to(device)
    
    criterion = nn.CrossEntropyLoss(ignore_index=0) # Pad 토큰 무시
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    model.train()
    print("학습 시작...")
    
    for epoch in range(n_epochs):
        src, tgt_input, tgt_output = make_data(batch_size, seq_len, vocab_size)
        src, tgt_input, tgt_output = src.to(device), tgt_input.to(device), tgt_output.to(device)
        
        optimizer.zero_grad()
        
        # Forward
        output = model(src, tgt_input)
        
        # Loss 계산 (output: [batch, seq, vocab], tgt: [batch, seq])
        loss = criterion(output.view(-1, vocab_size), tgt_output.view(-1))
        
        # Backward
        loss.backward()
        optimizer.step()
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch+1}/{n_epochs}], Loss: {loss.item():.4f}")
            
    print("학습 완료!")
    return model, vocab_size

def inference(model, src, vocab_size):
    """
    학습된 모델을 사용하여 추론(Greedy Decoding)을 수행합니다.
    """
    model.eval()
    device = next(model.parameters()).device
    
    src = src.unsqueeze(0).to(device) # 배치 차원 추가
    sos_eos_token = vocab_size - 1
    
    # 디코더 초기 입력: [SOS]
    tgt_input = torch.tensor([[sos_eos_token]]).to(device)
    
    print(f"\n입력 시퀀스: {src.squeeze().tolist()}")
    print("예측 시작: ", end="")
    
    with torch.no_grad():
        for _ in range(src.size(1) + 2): # 최대 길이만큼 반복
            # 현재까지의 디코더 입력으로 다음 토큰 예측
            output = model(src, tgt_input)
            
            # 마지막 시점의 예측 단어 가져오기
            next_token_logits = output[:, -1, :]
            next_token = next_token_logits.argmax(dim=-1).unsqueeze(1)
            
            print(f"{next_token.item()} ", end="")
            
            # EOS 토큰이면 중단
            if next_token.item() == sos_eos_token:
                break
                
            # 예측된 토큰을 다음 입력에 추가
            tgt_input = torch.cat([tgt_input, next_token], dim=1)
            
    print("\n")

if __name__ == "__main__":
    # 1. 모델 학습
    trained_model, vocab_size = train_model()
    
    # 2. 추론 테스트
    print("=== 추론 테스트 ===")
    # 테스트용 랜덤 데이터 생성
    test_seq_len = 10
    test_src = torch.randint(1, vocab_size - 2, (test_seq_len,))
    
    inference(trained_model, test_src, vocab_size)
