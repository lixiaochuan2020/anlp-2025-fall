from typing import Tuple
import torch

def reshape_for_broadcast(freqs_cis: torch.Tensor, x: torch.Tensor):
    """
    Helper function to reshape frequency tensor to have the same shape as the target tensor 'x'
    for the purpose of broadcasting the frequency tensor during element-wise operations.

    Args:
        freqs_cis (torch.Tensor): Frequency tensor to be reshaped.
        x (torch.Tensor): Target tensor for broadcasting compatibility.

    Returns:
        torch.Tensor: Reshaped frequency tensor.

    Raises:
        AssertionError: If the frequency tensor doesn't match the expected shape.
        AssertionError: If the target tensor 'x' doesn't have the expected number of dimensions.
    """
    ndim = x.ndim
    assert 0 <= 1 < ndim
    assert freqs_cis.shape == (x.shape[1], x.shape[-1])
    shape = [d if i == 1 or i == ndim - 1 else 1 for i, d in enumerate(x.shape)]
    return freqs_cis.view(shape)

def apply_rotary_emb(
    query: torch.Tensor,
    key: torch.Tensor,
    head_dim: int,
    max_seq_len: int,
    theta: float = 10000.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply rotary embeddings to input tensors using the given frequency tensor.

    This function applies rotary embeddings to the given query and key tensors. The rotation to each token
    embedding is a function of that token's position in the sequence, head_dim, and theta.
    The input tensors are reshaped as complex numbers to simplify your implementation.

    Args:
        query (torch.Tensor): Query tensor to apply rotary embeddings.
                              Shape: (batch_size, seqlen, n_local_heads, self.head_dim)
        key (torch.Tensor): Key tensor to apply rotary embeddings.
                              Shape: (batch_size, seqlen, n_local_kv_heads, self.head_dim)
        head_dim (int): Dimension of each attention head.
        max_seq_len (int): Maximum sequence length supported by model.
    Returns:
        Tuple[torch.Tensor, torch.Tensor]: Tuple of modified query tensor and key tensor with rotary embeddings.
    """

    _, seqlen, _, _ = query.shape
    device = query.device
    ori_query,ori_key = query.dtype, key.dtype
    # todo
    #
    # Please refer to Lecture 5 slides in https://cmu-l3.github.io/anlp-fall2025/static_files/anlp-f2025-05-transformers.pdf
    # and Section 3 in https://arxiv.org/abs/2104.09864.

    # reshape xq and xk to match the complex representation
    query_real, query_imag = query.float().reshape(query.shape[:-1] + (-1, 2)).unbind(-1)
    key_real, key_imag = key.float().reshape(key.shape[:-1] + (-1, 2)).unbind(-1)
    # This separates each query/key vector into its odd and even indices (assuming *one-indexing*).
    # query_real contains q_1, q_3, q_5, ... and query_imag contains q_2, q_4, q_6, ...

    # First, compute the trigonometric values in the second and fourth columns in
    # slide 49 (linked above).
    # d = min(seqlen, max_seq_len)
    # if d != seqlen:
    #     query_real = query_real[:, :d, :, :]
    #     query_imag = query_imag[:, :d, :, :]
    #     key_real = key_real[:, :d, :, :]
    #     key_imag = key_imag[:, :d, :, :]
    if seqlen > max_seq_len:
        raise ValueError("Sequence length is greater than max sequence length")
    d = seqlen
    theta_pos = theta ** (-torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
    theta_pos = torch.arange(0, d, device=device, dtype=torch.float32).view(-1, 1) @ theta_pos.view(1, -1) # (seqlen, head_dim/2)
    cos_rope_matrix = torch.cos(theta_pos) # each element is cos(m*theta_i), where i <= head_dim/2
    sin_rope_matrix = torch.sin(theta_pos)
    query_real_rope = torch.mul(query_real.transpose(1, 2), cos_rope_matrix) - torch.mul(query_imag.transpose(1, 2), sin_rope_matrix) # (batch, local_heads, seqlen, head_dim/2)
    query_imag_rope = torch.mul(query_real.transpose(1, 2), sin_rope_matrix) + torch.mul(query_imag.transpose(1, 2), cos_rope_matrix)
    key_real_rope = torch.mul(key_real.transpose(1, 2), cos_rope_matrix) - torch.mul(key_imag.transpose(1, 2), sin_rope_matrix)
    key_imag_rope = torch.mul(key_real.transpose(1, 2), sin_rope_matrix) + torch.mul(key_imag.transpose(1, 2), cos_rope_matrix)
    # Then combine the real and imaginary parts back together. 
    query_rope = torch.stack([query_real_rope, query_imag_rope], dim=-1).transpose(1, 2).reshape(query.shape)
    key_rope = torch.stack([key_real_rope, key_imag_rope], dim=-1).transpose(1, 2).reshape(key.shape)
    
    
    # Then, combine these trigonometric values with the tensors query_real, query_imag,
    # key_real, and key_imag.

    # Return the rotary position embeddings for the query and key tensors
    query_out = query_rope.type(ori_query)
    key_out = key_rope.type(ori_key)
    return query_out, key_out