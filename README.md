# Laboratório 3 - Implementando o decoder 

Simulando os componentes principais do decoder de um Transformer: máscara causal, cross-attention e loop de inferência auto-regressivo.

---

## Pré-requisitos

- Python 3.8+
- NumPy

Instale a dependência com:

```bash
pip install numpy
```

---

## Como rodar

```bash
python decoder_transformer.py
```

---

## O que o código faz

A execução passa por três etapas principais:

**1. Máscara Causal (Look-Ahead Mask)**  
Cria uma máscara triangular superior preenchida com `-inf` para impedir que o decoder enxergue tokens futuros. Imprime a matriz da máscara e os pesos de atenção resultantes como prova real.

**2. Cross-Attention (Ponte Encoder-Decoder)**  
Projeta vetores fictícios de encoder e decoder nas matrizes Q, K e V e computa o cross-attention.

**3. Loop de Inferência Auto-Regressivo**  
A partir do token `<START>`, gera tokens um a um (até 20 passos ou até encontrar `<EOS>`), imprimindo a cada passo o token escolhido, seu ID e sua probabilidade.

---

## Saída esperada

```
Máscara padrão:
[[ 0. -inf -inf -inf -inf]
 [ 0.  0.  -inf -inf -inf]
 ...

Prova: todas as linhas do triangulo superior são 0.0.

Sequencia inicial : ['<START>']

Passo  1: 'palavra_XXXX' (id=XXXX, prob=0.XXXXXX)
Passo  2: 'palavra_XXXX' (id=XXXX, prob=0.XXXXXX)
...
```

> Os tokens e probabilidades variam a cada execução por conta da inicialização aleatória dos pesos.

---

## Observações

- Os pesos são inicializados aleatoriamente com valores pequenos (`* 0.1` ou `* 0.01`) para evitar colapso do softmax.
- O vocabulário é fictício (`vocab_size = 10.000`), só para demonstrar o fluxo do loop auto-regressivo.
- A lógica de `softmax`, `layer_norm` e `scaled_dot_product_attention` foram tiradas do Lab 2.

## Uso de IA generativa

- Sintaxe do numpy e python
- Estilização desse README
