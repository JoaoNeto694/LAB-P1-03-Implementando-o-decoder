import numpy as np

# Copiei do LAB 2 para fazer aqui também
def softmax(x):
    e_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e_x / e_x.sum(axis=-1, keepdims=True)

def scaled_dot_product_attention(Q, K, V, mask=None):
    d_k_local = Q.shape[-1]
    scores    = Q @ K.transpose(0, 2, 1)
    scores    = scores / np.sqrt(d_k_local)
    # Só adicionei a soma da máscara por conta do seft-attention do decoder
    if mask is not None:
        scores = scores + mask
    weights = softmax(scores)
    output  = weights @ V
    return output, weights

def layer_norm(X, epsilon=1e-6):
    mean = np.mean(X, axis=-1, keepdims=True)
    var  = np.var(X,  axis=-1, keepdims=True)
    return (X - mean) / np.sqrt(var + epsilon)


# Passo 1: Mascara Causal (Look-Ahead Mask)
# Criei a máscara para impedir que o decoder veja os tokens futuros durante a auto-regressão.
def create_causal_mask(seq_len):
    mask = np.triu(np.full((seq_len, seq_len), -np.inf), k=1)
    return mask

# Prova real pedida no documento
seq_len = 5
mask = create_causal_mask(seq_len)

print("\nMáscara padrão:")
print(mask)

Q_demo = np.random.randn(1, seq_len, seq_len)
K_demo = np.random.randn(1, seq_len, seq_len)

# Multipliquei matrizes fictícias Q e K e adicionando a máscara ao resultado
scores_masked = (Q_demo @ K_demo.transpose(0, 2, 1) / np.sqrt(seq_len)) + mask
weights_demo  = softmax(scores_masked)

print(np.round(weights_demo[0], 4))
print("\nProva: todas as linhas do triangulo superior são 0.0.")

# Passo 2: Ponte Encoder-Decoder (Cross-Attention)

d_model = 512

# Aqui foram criados tensores  fictícios  
# para  simular  a  saída  do  Encoder e o que ele já gerou
encoder_output = np.random.randn(1, 10, d_model) * 0.1
decoder_state  = np.random.randn(1,  4, d_model) * 0.1

# Depois foi criado Q, K e V pelas projeções do cross-attention
W_Q_cross = np.random.randn(d_model, d_model) * 0.1
W_K_cross = np.random.randn(d_model, d_model) * 0.1
W_V_cross = np.random.randn(d_model, d_model) * 0.1

# Nota: Assim como no lab 2, os pesos foram inicializados com valores pequenos para evitar que o softmax colapse. 
# Tive esse problema e perguntei a IA o que fazer, e ela me sugeriu isso.

# Implementei o cross attention com as projeções e a seld attention sem máscara.
def cross_attention(encoder_out, dec_state):
    Q = dec_state   @ W_Q_cross 
    K = encoder_out @ W_K_cross 
    V = encoder_out @ W_V_cross 

    output, weights = scaled_dot_product_attention(Q, K, V, mask=None)
    return output, weights

cross_out, cross_weights = cross_attention(encoder_output, decoder_state)

# Passo 3: Simulando o Loop de Inferência Auto-Regressivo 
# Criei aqui uma lista de palavras fictícia para o vocabulário, onde o índice é o ID do token e o valor é a palavra correspondente.
vocab_size = 10_000
vocab = {i: f"palavra_{i}" for i in range(vocab_size)}
vocab[0]   = "<START>"
vocab[1]   = "<EOS>"

# Projeção linear final
W_lm_head = np.random.randn(d_model, vocab_size) * 0.01

def generate_next_token(current_sequence, encoder_out):
   
    seq_atual = len(current_sequence)

    # Ordem de execução dentro do decoder:
    # 1. Embedding ficticio
    X_dec = np.random.randn(1, seq_atual, d_model) * 0.1

    # 2. Masked Self-Attention
    mask_dec  = create_causal_mask(seq_atual)
    W_Q_self  = np.random.randn(d_model, d_model) * 0.1
    W_K_self  = np.random.randn(d_model, d_model) * 0.1
    W_V_self  = np.random.randn(d_model, d_model) * 0.1
    Q_s = X_dec @ W_Q_self
    K_s = X_dec @ W_K_self
    V_s = X_dec @ W_V_self
    self_att_out, _ = scaled_dot_product_attention(Q_s, K_s, V_s, mask=mask_dec)

    # 3. Add & Norm
    X_dec = layer_norm(X_dec + self_att_out)

    # 4. Cross-Attention
    cross_out, _ = cross_attention(encoder_out, X_dec)

    # 5. Add & Norm
    X_dec = layer_norm(X_dec + cross_out)

    # 6. Pega o ultimo token e projeta para o vocabulario
    last_vec = X_dec[0, -1, :]                
    logits   = last_vec @ W_lm_head            

    # 7. Softmax -> probabilidades
    probs = softmax(logits[np.newaxis, :])[0] 
    return probs

# Loop de inferencia auto-regressivo
MAX_TOKENS = 20
sequence   = ["<START>"]

print(f"\nSequencia inicial : {sequence}\n")

step = 0
while True:
    step += 1

    probs = generate_next_token(sequence, encoder_output)
    next_token_id = int(np.argmax(probs))
    next_token = vocab[next_token_id]

    print(f"Passo {step:2d}: '{next_token}' (id={next_token_id}, prob={probs[next_token_id]:.6f})")

    sequence.append(next_token)

    if next_token == "<EOS>":
        print(f"\nToken <EOS> detectado. Geração encerrada.")
        break

    if step >= MAX_TOKENS:
        print(f"\nLimite de {MAX_TOKENS} tokens atingido. Geração encerrada.")
        break

print(f"\nFrase final gerada:")
print("  " + " ".join(sequence))