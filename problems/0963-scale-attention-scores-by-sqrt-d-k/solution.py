import numpy as np

def scaled_attention_weights(Q: np.ndarray, K: np.ndarray) -> list:
    """
    Compute scaled dot-product attention weights.

    Args:
        Q: (n_q, d_k) query matrix
        K: (n_k, d_k) key matrix

    Returns:
        Attention weights of shape (n_q, n_k) as a nested list,
        each entry rounded to 4 decimal places.
    """
    Q_arr = np.array(Q, dtype=float)
    K_arr = np.array(K, dtype=float)
    dim = Q_arr.shape[1]
    scores = (Q_arr @ K_arr.T)/np.sqrt(dim)
    exp_scores = np.exp(scores)
    att_weights = exp_scores/np.sum(exp_scores,axis=1,keepdims=True)
    return att_weights
