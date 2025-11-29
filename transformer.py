import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class PositionalEncoding(nn.Module):
    """
    입력 임베딩에 위치 정보를 추가하는 모듈입니다.
    순서가 없는 Attention 메커니즘을 보완하기 위해 사용됩니다.
    """
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        
        # 위치 인코딩 행렬 생성
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        # 사인(Sine)과 코사인(Cosine) 함수 적용
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # 입력 x에 위치 인코딩을 더함
        # x: [batch_size, seq_len, d_model]
        x = x + self.pe[:, :x.size(1)]
        return x

class ScaledDotProductAttention(nn.Module):
    """
    Query, Key, Value를 사용하여 Attention Score를 계산하는 모듈입니다.
    """
    def __init__(self):
        super(ScaledDotProductAttention, self).__init__()

    def forward(self, Q, K, V, mask=None):
        """
        Q: [batch_size, n_heads, len_q, d_k]
        K: [batch_size, n_heads, len_k, d_k]
        V: [batch_size, n_heads, len_v, d_v]
        mask: [batch_size, n_heads, len_q, len_k] (Optional)
        """
        d_k = K.size(-1)
        
        # Attention Score 계산: (Q @ K^T) / sqrt(d_k)
        scores = torch.matmul(Q, K.transpose(-1, -2)) / math.sqrt(d_k)
        
        # 마스킹 적용 (필요한 경우)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        # Softmax를 통해 확률 분포로 변환
        attn = F.softmax(scores, dim=-1)
        
        # Value와 가중합 계산
        output = torch.matmul(attn, V)
        return output, attn

class MultiHeadAttention(nn.Module):
    """
    여러 개의 Attention Head를 사용하여 다양한 정보 공간을 학습하는 모듈입니다.
    """
    def __init__(self, d_model, n_heads):
        super(MultiHeadAttention, self).__init__()
        assert d_model % n_heads == 0
        
        self.d_k = d_model // n_heads
        self.n_heads = n_heads
        self.d_model = d_model
        
        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        self.fc = nn.Linear(d_model, d_model)
        self.attention = ScaledDotProductAttention()

    def forward(self, Q, K, V, mask=None):
        batch_size = Q.size(0)
        len_q = Q.size(1)
        len_k = K.size(1)
        len_v = V.size(1)
        
        # Linear Projection & Split Heads
        # [batch_size, seq_len, d_model] -> [batch_size, n_heads, seq_len, d_k]
        q_s = self.W_Q(Q).view(batch_size, len_q, self.n_heads, self.d_k).transpose(1, 2)
        k_s = self.W_K(K).view(batch_size, len_k, self.n_heads, self.d_k).transpose(1, 2)
        v_s = self.W_V(V).view(batch_size, len_v, self.n_heads, self.d_k).transpose(1, 2)
        
        # 마스크 차원 조정 (Head 차원 추가) - 이미 4차원으로 들어오므로 제거
        # if mask is not None:
        #     mask = mask.unsqueeze(1)
            
        # Scaled Dot-Product Attention 수행
        context, attn = self.attention(q_s, k_s, v_s, mask)
        
        # Concat Heads
        # [batch_size, n_heads, seq_len, d_k] -> [batch_size, seq_len, d_model]
        context = context.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        
        # Final Linear Layer
        output = self.fc(context)
        return output, attn

class PositionwiseFeedForward(nn.Module):
    """
    각 위치마다 개별적으로 적용되는 Feed-Forward Network입니다.
    두 개의 선형 변환과 ReLU 활성화 함수로 구성됩니다.
    """
    def __init__(self, d_model, d_ff):
        super(PositionwiseFeedForward, self).__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.fc2(self.relu(self.fc1(x)))

class EncoderLayer(nn.Module):
    """
    인코더의 한 레이어를 구성하는 클래스입니다.
    Self-Attention과 Feed-Forward Network로 구성되며,
    Residual Connection과 Layer Normalization이 적용됩니다.
    """
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super(EncoderLayer, self).__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads)
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # Sub-layer 1: Self-Attention
        attn_output, _ = self.self_attn(x, x, x, mask)
        x = self.norm1(x + self.dropout(attn_output))
        
        # Sub-layer 2: Feed-Forward
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout(ff_output))
        return x

class DecoderLayer(nn.Module):
    """
    디코더의 한 레이어를 구성하는 클래스입니다.
    Masked Self-Attention, Encoder-Decoder Attention, Feed-Forward Network로 구성됩니다.
    """
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super(DecoderLayer, self).__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads)
        self.enc_attn = MultiHeadAttention(d_model, n_heads)
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, enc_output, src_mask=None, tgt_mask=None):
        # Sub-layer 1: Masked Self-Attention
        attn_output, _ = self.self_attn(x, x, x, tgt_mask)
        x = self.norm1(x + self.dropout(attn_output))
        
        # Sub-layer 2: Encoder-Decoder Attention
        # Query는 디코더의 x, Key와 Value는 인코더의 출력(enc_output) 사용
        attn_output, _ = self.enc_attn(x, enc_output, enc_output, src_mask)
        x = self.norm2(x + self.dropout(attn_output))
        
        # Sub-layer 3: Feed-Forward
        ff_output = self.feed_forward(x)
        x = self.norm3(x + self.dropout(ff_output))
        return x

class Encoder(nn.Module):
    def __init__(self, d_model, n_layers, n_heads, d_ff, dropout):
        super(Encoder, self).__init__()
        self.layers = nn.ModuleList([EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        
    def forward(self, x, mask=None):
        for layer in self.layers:
            x = layer(x, mask)
        return x

class Decoder(nn.Module):
    def __init__(self, d_model, n_layers, n_heads, d_ff, dropout):
        super(Decoder, self).__init__()
        self.layers = nn.ModuleList([DecoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        
    def forward(self, x, enc_output, src_mask=None, tgt_mask=None):
        for layer in self.layers:
            x = layer(x, enc_output, src_mask, tgt_mask)
        return x

class Transformer(nn.Module):
    """
    Transformer 전체 모델 클래스입니다.
    """
    def __init__(self, src_vocab_size, tgt_vocab_size, d_model=512, n_layers=6, n_heads=8, d_ff=2048, dropout=0.1, max_len=5000):
        super(Transformer, self).__init__()
        
        self.src_embedding = nn.Embedding(src_vocab_size, d_model)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_len)
        
        self.encoder = Encoder(d_model, n_layers, n_heads, d_ff, dropout)
        self.decoder = Decoder(d_model, n_layers, n_heads, d_ff, dropout)
        
        self.fc_out = nn.Linear(d_model, tgt_vocab_size)
        self.dropout = nn.Dropout(dropout)
        
        # 가중치 초기화 (Xavier Initialization)
        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def make_src_mask(self, src):
        # Pad 토큰(0)에 대한 마스크 생성
        # [batch_size, 1, 1, src_len]
        return (src != 0).unsqueeze(1).unsqueeze(2)

    def make_tgt_mask(self, tgt):
        # Pad 토큰 마스크 + Look-ahead 마스크 (미래 정보 가리기)
        tgt_pad_mask = (tgt != 0).unsqueeze(1).unsqueeze(3)
        
        tgt_len = tgt.size(1)
        tgt_sub_mask = torch.tril(torch.ones((tgt_len, tgt_len), device=tgt.device)).bool()
        
        # [batch_size, 1, tgt_len, tgt_len]
        return tgt_pad_mask & tgt_sub_mask

    def forward(self, src, tgt):
        # 마스크 생성
        src_mask = self.make_src_mask(src)
        tgt_mask = self.make_tgt_mask(tgt)
        
        # 임베딩 + 위치 인코딩
        src = self.dropout(self.pos_encoding(self.src_embedding(src) * math.sqrt(self.src_embedding.embedding_dim)))
        tgt = self.dropout(self.pos_encoding(self.tgt_embedding(tgt) * math.sqrt(self.tgt_embedding.embedding_dim)))
        
        # 인코더
        enc_output = self.encoder(src, src_mask)
        
        # 디코더
        dec_output = self.decoder(tgt, enc_output, src_mask, tgt_mask)
        
        # 출력층
        output = self.fc_out(dec_output)
        return output
