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

#  Multiplique matrizes fictícias Q e K e adicionando a máscara ao resultado
scores_masked = (Q_demo @ K_demo.transpose(0, 2, 1) / np.sqrt(seq_len)) + mask
weights_demo  = softmax(scores_masked)

print(np.round(weights_demo[0], 4))
print("\nProva: todas as linhas do triangulo superior são 0.0.")
