# Please help me to answer all questions in the comments
import torch
import torch.nn as nn
import torch.nn.functional as F
import math 
from dataclasses import dataclass # What is this for?
from typing import Optional 

@dataclass
class ModelArgs:
    dim: int = 4_096
    n_layer: int = 32
    n_heads: int = 32 # Number of heads for the queries
    n_kv_heads: Optional[int] = None # of heads for the K and V
    vocab_size: int = -1 # This will be set when we load the tokinzer
    multiple_of: int = 256
    ffn_dim_multiplier: Optional[float]  = None # To mantain constant number of parameters vs regular transformer because GQA reduces # params, but the FFN icnreases to compensate.
    norm_eps: float = 1e-5 # Very small value needed for the Normalization procedure, so we never divide by zero 

    # Needed for KV cache
    max_batch_size: int = 32
    max_seq_len: int = 2_048

    device: str = None

def precompute_theta_pos_frequencies(head_dim: int, seq_len: int, device: str, theta: float = 10_000.0):
    # As written in the paper, the dimension of the embedding should be divisible by 2.
    assert head_dim % 2 == 0, "Dimension should be even number"
    # Build the theta parameters
    # According to the formula: theta_i = 10,000 ^ (-2(i-1)/dim) for i = [1, 2, ... d/2]
    # Shape (head_dim / 2): total number of different thetas
    theta_numerator = torch.arange(0, head_dim, 2).float() # This is this part "2(i-1)" of the above formula.
    theta = 1.0 / (theta ** (theta_numerator / head_dim)).to(device) 

    # Now that we have the thetas, the next thing is to define the m's
    # after that we can build the two vectors (of cos and sin)


    # Because the m's are the position of a token in a sequence can by many, 
    # we use the max_seq_len multiplied by 2 as input to the current function 

    # Construct the position of the 'm' parameter
    # Shape: Seq_len
    m = torch.arange(seq_len, device=device)
    
    # Multiply each of theta by each position, for that we can use the outer product
    # Shape: Seq_len -> outer product* (Head_dim / 2) -> (Seq_len, Head_dim / 2)
    freqs = torch.outer(m, theta) # This takes first element of the first vector and multiplies with every single element of the second vector
    # then takes the second element of the first vector and multiplies with every element of the second vector and so on

    # We can compute complex numbers in the polar form: c = R * m * theta, where R = 1 as follows:
    # (Seq_len, Head_Dim / 2) -> (Seq_Len, Head_Dim / 2)
    freqs_complex = torch.polar(torch.ones_like(freqs), freqs)

    return freqs_complex # All the thetas for all possible positions

def apply_rotary_embeddings(x: torch.Tensor, freq_complex: torch.Tensor, device: str ): # freq_complex is the output, but only for the positions of x, not of all possible positions
    # Shape (B, Seq_len, Head_Dim) -> (B, Seq_len, H, Head_dim / 2)
    x_complex = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2)) # What is inside of view_as_complex() is saying take two consecutive dimensions and group them 
    # Explanation of the reshape. The input will be the exact dimension size of each of the 4 dimensions
    # The first two will be the same as the input. They are extracted with "*x.shape[:-1]", grabs all the dimension size except the last one, and return is as individual numbers thanks to the 'x'. 1,2 instead of [1,2]
    # then the -1 means, This dimension will be inferred depending on the values of the other dimensions
    # the 2 means that it will create pairs of numbers, which then will be our real and imaginary 

    # (Seq_len, Head_Dim / 2) -> (1, Seq_len, 1, Head_Dim / 2)
    freq_complex = freq_complex.unsqueeze(0).unsqueeze(2)
    
    # We do transformation 2 of the OneNote notes
    # (B, Seq_Len, H, Head_Dim / 2) * (1, Seq_Len, Head?dim /2) * (B, Seq_len, H, Head_Dim / 2)
    # OjO! H: Number of Heads, not its dimension
    x_rotated = x_complex * freq_complex
    
    # Transformation #3
    # (B, Seq_Len, H, Head_Dim / 2) -> (B, Seq_Len, H, Head_Dim / 2, 2)
    x_out = torch.viw_as_real(x_rotated)
    # (B, Seq_Len, H, Head_Dim / 2, 2) -> (B, Seq_Len, H, Head_Dim)
    x_out = x_out.reshape(*x.shape)
    return x_out.type_as(x).to(device)

def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch_size, seq_len, n_kv_heads, head_dim = x.shape
    if n_rep == 1:
        return x
    else:
        return (
            #(B, Seq_Len, N_KV_Heads, 1, Head_Dim)
            x[:, :, :, None, :] # The None adds the extra dimension (the one that is 1)
            .expand(batch_size, seq_len, n_kv_heads, n_rep, head_dim)
            .reshape(batch_size, seq_len, n_kv_heads * n_rep, head_dim)
        )
        


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        
        # The gamma parameter
        self.weight = nn.Parameter(torch.ones(dim))
    def _norm(self, x: torch.Tensor):
        # (B, Seq_Len, Dim) * (B * Seq_Len, 1) = (B, Seq_Len, Dim)
        # rsqrt: 1 / sqrt(x)
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        
    def forward(self, x: torch.Tensor): 
        # (Dim) * (B, Seq_Len, Dim) = (B, Seq_Len, Dim)
        return self.weight * self._norm(x.float()).type_as(x)

class FeedForward(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()

        hidden_dim = 4 * args.dim
        hidden_dim = int(2 * hidden_dim / 3)
        if args.ffn_dim_multiplier is not None:
            hidden_dim = int(args.ffn_dim_multiplier * hidden_dim)
        # Round the hidden_dim to the nearest multiple of the multiple_of parameter
        hidden_dim = args.multiple_of * ((hidden_dim + args.multiple_of - 1) // args.multiple_of)
        # Example. Hidden_size = 7, multiple of = 5
        # (7 + 4) // 5 = 2
        # 2 *  == 10 

        self.w1 = nn.Linear(args.dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, args.dim, bias=False)
        self.w3 = nn.Linear(args.dim, hidden_dim, bias=False)
    
    def forward(self, x: torch.Tensor):
        swish = F.silu(self.w1(x))
        x_V = self.w3(x)
        x = swish * x_V
        x = self.w2(x)
        return x

    

class EncoderBlock(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()

        self.n_heads = args.n_heads
        self.dim = args.dim
        self.head_dim = args.dim // args.n_heads

        self.attention = SelfAttention(args)
        self.feed_forward = FeedForward(args)

        # Normalization
        self.attention_norm = RMSNorm(args.dim, eps=args.norm_eps)
        # Normalization before the FeedForward block
        self_ffn_norm = RMSNorm(args.dim, eps=args.norm_eps)

        def forward(self, x: torch.Tensor, start_pos: int, freq_complex: torch.Tensor):
            # (B, Seq_Len, Dim) +  (B, Seq_Len, Dim)(B, Seq_Len, Dim) -> (B, Seq_Len, Dim)
            h = x + self.attention.forward(self.attention_norm(x), start_pos, freq_complex)
            out = h + self.feed_forward(self.ffn_norm(h))
            return out
    
class SelfAttention(nn.Module):
    
    def __init__(self, args = ModelArgs):
        super().__init__()

        #  Indicates the number of heads fr the Key and Value
        self.n_kv_heads = args.n_heads if args.n_kv_heads is None else args.n_kv_heads
        # Indicates the number of heads for the Queries
        self.n_heads_q = args.n_heads
        # Indicates how many times the Key and Values should be repeated to match the head of the Queries
        self.n_rep = self.n_heads_q // self.n_kv_heads # Ratio of number of heads of query per number of kv heads
        # Indicates the dimension of each head
        self.head_dim = args.dim // args.n_heads

        self.wq = nn.Linear(args.dim, args.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(args.dim, self.n_kv_heads * self.head_dim, bias=True) # Por que aca si tiene bias?
        self.wv = nn.Linear(args.dim, self.n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(self.n_kv_heads * self.head_dim, bias=False)

        self.cache_k = torch.zeros(args.max_batch_size, args.max_seq_len, self.n_kv_heads, self.head_dim)
        self.cache_v = torch.zeros(args.max_batch_size, args.max_seq_len, self.n_kv_heads, self.head_dim)

    def forward(self, x: torch.Tensor, start_pos: int, freqs_complex: torch.Tensor):
        batch_size, seq_len, _ = x.shape # (B, 1, Dim). It is one because we are in inference mode and using KV caching

        # Apply the Wq, Wk, and Wv matrices to queries, keys, and values
        # (B, 1, Dim) -> (B, 1, H_Q * Head_Dim)
        xq = self.wq(x)
        # (B, 1, Dim) -> (B, 1, H_KV * Head_Dim). The last dimension may be smaller than the last dim of xq
        xk = self.wk(x)
        xv = self.wv(x)

        # Now we divide by the correspondent number of heads
        # (B, 1, H_Q * Head_Dim) -> (B, 1, H_Q, Head_Dim)
        xq  = xq.view(batch_size, seq_len, self.n_heads_q, self.head_dim)
        # (B, 1, H_KV * Head_Dim) -> (B, 1, H_KV, Head_Dim)
        xk = xk.view(batch_size, seq_len, self.n_kv_heads, self.head_dim)
        xv = xv.view(batch_size, seq_len, self.n_kv_heads, self.head_dim)

        # Applying rotary positional encoding (remember is only for the Q and K, why?)
        # Does not change shape of the tensors
        xq = apply_rotary_embeddings(xq, freqs_complex, device=x.device)
        xk = apply_rotary_embeddings(xk, freqs_complex, device=x.device)

        # Replace the  entry in the cache for this token
        self.cache_k[:batch_size, start_pos:start_pos + seq_len] = xk
        self.cache_v[:batch_size, start_pos:start_pos + seq_len] = xv

        # Retrieve all cached keys and values so far
        # (B, Seq_Len_KV, H_KV, Head_Dim)
        keys = self.cache_k[:batch_size, 0:start_pos + seq_len]
        values = self.cache_v[:batch_size, 0:start_pos + seq_len]

        # Repeat the heads of the K and V to reach the number of heads of the queries
        keys = repeat_kv(keys, self.n_rep)
        values = repeat_kv(values, self.n_rep)

        # (B, 1, H_Q, Head_Dim) -> (B, H_Q, 1, Head_Dim)
        xq = xq.transpose(1, 2)
        keys = keys.transpose(1, 2)
        values = values.transpose(1,2)

        # (B, H_Q, 1, Head_Dim) @ (B, H_Q, Head_Dim, Seq_Len_KV) -> (B, H_Q, 1, Seq_Len_KV)
        scores = torch.matmul(xq, keys.transpose(2, 3)) / math.sqrt(self.head_dim)
        scores = F.softmax(scores.float(), dim=-1).type_as(xq)

        # (B, H_Q, 1, Seq_Len) @ (B, H_Q, Seq_Len_KV, Head_Dim) -> (B, H_Q, 1, Head_Dim)
        output = torch.matmult(scores, values)

        # (B, H_Q, 1, Head_Dim) -> (B, 1, H_Q, Head_Dim) -> (B, 1, Dim)
        output = (output.transpose(1, 2).contiguous().view(batch_size, seq_len, -1))
        return self.wo(output) # (B, 1, Dim) -> (B, 1, Dim)






         







            



class Transformer(nn.Module):  
    def __init__(self, args : ModelArgs) -> None:
        super().__init__()

        assert args.vocab_size != -1, "Vocab size must be set"

        # Setting the argument values
        self.args = args
        self.vocab_size = args.vocab_size
        self.n_layers = args.n_layer # This is the nuber of the transformer (encoder) blocks, the ones dotted in the architecture picture represented as Nx
        self.tok_embeddings = nn.Embedding(self.vocab_size, self.args.dim)

        self.layers = nn.ModuleList()
        for _ in range(self.n_layers): # Loop to create all the blocks
            self.layers.append(EncoderBlock(args)) 

        self.norm = RMSNorm(args.dim, eps=args.norm_eps)
        self.output = nn.Linear(args.dim, args.vocab_size, bias=False)

        # Pre-compute the frecuencies of the Rotary Positional encoding (RoPE) 
        self.freqs_complex = precompute_theta_pos_frequencies(self.args.dim // self.args.n_heads, 
                                                                self.args.max_seq_len * 2,
                                                                device=self.args.device)
    def forward(self, tokens: torch.Tensor, start_pos: int):
        # (B, Seq_len)
        batch_size, seq_len = tokens.shape
        assert seq_len == 1, "Only one token at a time can be processed" # Making sure the sequence length is equal to 1

        # (B, Seq_len) -> (B, Seq_len, Dim)
        h = self.tok_embeddings(tokens)

        # Retrieve the pairs (m, theta) corresponding to the positions [start_pos, start_pos + seq_len]
        freq_complex = self.freqs_complex[start_pos:start_pos + seq_len]

        # Consecutively apply all the encoder layers
        for layer in self.layers:
            h = self.layers(h, start_pos, freq_complex)
        h = self.norm(h)
        # CHECK if this dimension transformation is correct: (B, Seq_len, Dim) -> (B, Seq_len, Vocab_size)
        output = self.output(h).float()
        