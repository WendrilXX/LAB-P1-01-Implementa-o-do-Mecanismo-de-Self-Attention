import numpy as np


def scaled_dot_product_attention(query, key, value):
    """
    Implementa o mecanismo de Scaled Dot-Product Attention.
    
    Calcula a atenção entre queries e keys, aplicando normalização e escalamento,
    depois pondera os values pelos pesos de atenção calculados.
    
    Formula: Attention(Q, K, V) = softmax(QK^T / √d_k) V
    
    Parameters
    ----------
    query : np.ndarray
        Matriz de Queries (Q) de forma (sequence_length, d_k)
    key : np.ndarray
        Matriz de Keys (K) de forma (sequence_length, d_k)
    value : np.ndarray
        Matriz de Values (V) de forma (sequence_length, d_v)
    
    Returns
    -------
    np.ndarray
        Saída da atenção de forma (sequence_length, d_v)
    """
    
    # Passo 1: Calcular similaridade através do produto escalar QK^T
    scores = np.matmul(query, key.transpose())
    
    # Passo 2: Escalar os scores pela raiz quadrada da dimensão
    # Este escalamento é crucial para evitar valores muito grandes
    # antes da aplicação do softmax
    dimension_key = key.shape[1]
    scaling_factor = np.sqrt(dimension_key)
    scaled_scores = scores / scaling_factor
    
    # Passo 3: Aplicar softmax linha por linha
    # Passo 3a: Exponencial dos scores escalados
    exponentials = np.exp(scaled_scores)
    
    # Passo 3b: Somar linha por linha (para normalização)
    sum_exponentials = np.sum(exponentials, axis=1, keepdims=True)
    
    # Passo 3c: Dividir para obter probabilidades (softmax)
    attention_weights = exponentials / sum_exponentials
    
    # Passo 4: Ponderar valores pela distribuição de atenção
    output = attention_weights @ value
    
    return output
