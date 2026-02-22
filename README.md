# LAB P1-01: Implementação do Mecanismo de Self-Attention

## 1. Objetivo

Implementar a lógica central do mecanismo de **Scaled Dot-Product Attention**, conforme descrito no paper "Attention Is All You Need". O foco é compreender a transformação das matrizes de Query (Q), Key (K) e Value (V) através da fórmula matemática fundamental de atenção.

## 2. Requisitos Técnicos Atendidos

✅ Implementação **sem usar bibliotecas de alto nível** de Deep Learning (Keras, PyTorch nn.MultiheadAttention)  
✅ Uso permitido de álgebra linear com **NumPy**  
✅ Linguagem: **Python**  
✅ Entrega via repositório **Git**

## 3. Como Executar o Código

### Passo 1: Criar ambiente virtual

```bash
python -m venv venv
```

### Passo 2: Ativar o ambiente

**Windows:**
```bash
venv\Scripts\activate
```

**Linux/macOS:**
```bash
source venv/bin/activate
```

### Passo 3: Instalar dependências

```bash
pip install -r requirements.txt
```

### Passo 4: Executar o script de teste

```bash
python test_lab_1.py
```

## 4. Explicação da Normalização e Fórmula

A implementação segue a fórmula de referência:

**Attention(Q, K, V) = softmax(QK^T / √d_k) V**

Onde:
- **Q**: Matriz de Queries
- **K**: Matriz de Keys
- **V**: Matriz de Values
- **d_k**: Dimensão dos vetores de Key
- **√d_k**: Raiz quadrada da dimensão (fator de escala)

### Por que escalar por √d_k?

O escalamento é fundamental para a estabilidade do treinamento:

1. **Sem escala**: Produtos escalares crescem proporcionalmente à dimensão (~d_k), causando valores muito grandes
2. **Com escala**: O softmax recebe valores normalizados, evitando saturação e gradientes que desaparecem
3. **Resultado**: Distribuição de probabilidade mais equilibrada e aprendizado mais estável

**Nota importante**: O Softmax é aplicado **linha por linha** após o escalamento, convertendo os scores em pesos que somam 1 para cada sequência.

## 5. Exemplo de Entrada e Saída Esperada

### Entrada

Matriz X de dimensões 4×3 (4 tokens com embeddings de dimensão 3):

```python
X = np.array([
    [0.2, 0.5, 0.3],
    [0.4, 0.1, 0.5],
    [0.3, 0.2, 0.4],
    [0.1, 0.6, 0.2]
])
```

Executar com Query=X, Key=X, Value=X:

```python
resultado = scaled_dot_product_attention(X, X, X)
```

### Saída Esperada

Matriz de dimensões 4×3 contendo a combinação ponderada dos valores:

```
[[0.247 0.356 0.347]
 [0.255 0.341 0.355]
 [0.252 0.346 0.352]
 [0.244 0.361 0.344]]
```

Cada linha representa um token, e os valores mostram o quanto de "atenção" é dedicado a cada dimensão da representação.

## 6. Estrutura do Repositório

```
.
├── laboratorio_1.py          # Implementação da função de Scaled Dot-Product Attention
├── test_lab_1.py             # Script de teste com exemplo numérico simples
├── requirements.txt          # Dependências do projeto (NumPy)
└── README.md                 # Documentação (este arquivo)
```

## 7. Critérios de Avaliação Atendidos

| Critério | Descrição | Peso |
|----------|-----------|------|
| **Logística de Matrizes** | Cálculo correto de QK^T e aplicação do Softmax linha por linha | 40% |
| **Scaling Factor** | Divisão correta por √d_k para estabilização | 20% |
| **Engenharia de Código** | Código limpo, variáveis semânticas, funções bem documentadas | 20% |
| **Documentação/Git** | README claro com instruções e commits com mensagens coerentes | 20% |

## 8. Notas Importantes

- A implementação utiliza **exclusivamente NumPy** para operações matriciais
- Não há uso de camadas prontas de Deep Learning
- Toda a lógica matemática é implementada do zero
- Código segue convenções Python (PEP 8)

## 9. Referências

- Paper: "Attention Is All You Need" (Vaswani et al., 2017)
- Implementação baseada em álgebra linear fundamental com NumPy
