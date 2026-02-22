import numpy as np
from laboratorio_1 import scaled_dot_product_attention


def test_attention_mechanism():
    """
    Teste do mecanismo de Scaled Dot-Product Attention.
    
    Valida a implementação com um exemplo numérico simples,
    verificando se as dimensões e valores estão corretos.
    """
    
    # Definir matriz de entrada (4 tokens, cada um com dimensão 3)
    X = np.array([
        [0.2, 0.5, 0.3],
        [0.4, 0.1, 0.5],
        [0.3, 0.2, 0.4],
        [0.1, 0.6, 0.2]
    ])
    
    print("=" * 60)
    print("TESTE DO MECANISMO DE SCALED DOT-PRODUCT ATTENTION")
    print("=" * 60)
    
    print("\n1. ENTRADA (Matriz X - 4 tokens x dimensão 3):")
    print(X)
    print(f"   Forma: {X.shape}")
    
    # Executar o mecanismo de atenção
    # Usando Q=X, K=X, V=X (self-attention)
    output = scaled_dot_product_attention(X, X, X)
    
    print("\n2. SAÍDA (Resultado da atenção):")
    print(output)
    print(f"   Forma: {output.shape}")
    
    # Validações
    print("\n3. VALIDAÇÕES:")
    
    # Verificar dimensões
    expected_shape = X.shape
    assert output.shape == expected_shape, \
        f"Erro: esperado {expected_shape}, obtido {output.shape}"
    print(f"   ✓ Dimensões corretas: {output.shape}")
    
    # Verificar se valores estão entre 0 e 1 (propriedade de atenção)
    assert np.all(output >= 0) and np.all(output <= 1), \
        "Erro: valores de atenção fora do intervalo [0, 1]"
    print(f"   ✓ Todos os valores estão em [0, 1]")
    
    # Verificar se não há NaNs ou infinitos
    assert not np.any(np.isnan(output)), "Erro: NaN detectado na saída"
    assert not np.any(np.isinf(output)), "Erro: valores infinitos na saída"
    print(f"   ✓ Sem NaNs ou valores infinitos")
    
    print("\n" + "=" * 60)
    print("TESTE CONCLUÍDO COM SUCESSO!")
    print("=" * 60)


if __name__ == "__main__":
    test_attention_mechanism()

