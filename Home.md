Welcome to the playAttention wiki!

# What is playAttention? 

Hi! This is a playground for understanding **Attention** and **Transformers**. This repository is my way of getting **hands-on experience** by building my first **Transformer-based language models**: **GPT** and **GPT2**. I hope it will be helpful to others who want to explore this fascinating field in the future.

> **Disclaimer**: This is an ongoing project—constantly evolving, growing, and being reviewed. As such, there may be mistakes, incomplete sections, or incorrect assumptions. Feedback and corrections are always welcome!

# Resources

This is a list of videos, tutorials, and posts that have helped me throughout my learning journey. I recommend taking your time to go through them—they're worth a careful look.

**[Alfredo Canziani](https://atcold.github.io/)**
- [Class on Attention and Transformers [video]](https://www.youtube.com/watch?v=fEVyfT-gLqQ&t=828s)

**[Andrej Karpathy](https://karpathy.ai/)** 
- [Let's build GPT: from scratch, in code, spelled out [video]](https://www.youtube.com/watch?v=kCc8FmEb1nY&list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ&index=7)
- [Let's reproduce GPT-2 (124M)](https://www.youtube.com/watch?v=l8pRSuU81PU&list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ&index=10)
- [build-nanogpt](https://github.com/karpathy/build-nanogpt)
- [nanGPT](https://github.com/karpathy/nanoGPT)

**Other**
- [Deep Learning.AI - How tranformer LLMs work [course]](https://learn.deeplearning.ai/courses/how-transformer-llms-work/lesson/nfshb/introduction)
- [Jalammar - Illustrated Transformer [post]](https://jalammar.github.io/illustrated-transformer/)
- [Borealis - Tutorial #14: Transformers I: Introduction [post] ](https://rbcborealis.com/research-blogs/tutorial-14-transformers-i-introduction/)
- [Borealis - Tutorial #16: Transformers II: Extensions [post] * review after training with nanoGPT](https://rbcborealis.com/research-blogs/tutorial-16-transformers-ii-extensions/)
- [Borealis - Tutorial #17: Transformers III Training [post] * review after training with nanoGPT](https://rbcborealis.com/research-blogs/tutorial-17-transformers-iii-training/)

# Transformer Architecture (Decoder Only)

<p align="center">
  <img src="https://raw.githubusercontent.com/iriacardiel/playAttention/master/media/transformers.png">
</p>

# The code repository

The code repository includes the implementation of both GPT and GPT-2 models, as well as the training scripts. The code is organized into several folders:

- **```models/```**: scritps ```model_GPT.py``` and ```model_GPT2.py``` contain the full architecture of the DIY-GPT models. It was built by following Karpathy's tutorials step by step, though you'll notice some differences in variable names, comments, refactoring, etc. I adapted it to what felt most intuitive for me—feel free to modify or build your own version as well.

-  **```train/```**: scritps ```train_GPT.py``` and ```train_GPT2.py``` load the configuration and the GPT models and launches the training loop. After training, an example of text generation will be executed, and a log files detailing the training process will be saved in the **```results/```** folder. For example, you can find the train / val loss plot that is generated during training:

<p align="center">
  <img src="https://raw.githubusercontent.com/iriacardiel/playAttention/master/results/GPT_training_20250722_1758_cuda:0/losses.png">
</p>

- **```Config.py```**: Defines the data model for the GPT models configuration, including hyperparameters and design choices related to the architecture. This configuration is necessary for loading and training the model. 

**Disclaimer**: This is an ongoing project—constantly evolving, growing, and being reviewed. As such, there may be mistakes, incomplete sections, or incorrect assumptions. Feedback and corrections are always welcome!

> **Environment** Setup

```
python -m venv venv
```

```
source venv/bin/activate && pip install -r requirements.txt
```

> **Training** GPT / GPT2 with **DDP** (supports single process):

```python
torchrun --standalone --nproc_per_node=1 train/train_GPT2.py
```

```python
torchrun --standalone --nproc_per_node=1 train/train_GPT.py
```

> **Training** GPT + GPT2 (sequentially):

```
make
```

# Architecture step by step:

## Data Loading

### Datasets

Two primary datasets are used in this project:

- **[Tiny Shakespeare](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt)** - A text file containing the complete works of William Shakespeare. Save it to `data/tiny_shakespeare/text/input.txt`. This dataset is only used for testing the GPT architecture, not big enough to train realistic models. It was used in Karpathys first GPT implementation tutorial.

- **[EduFineWEB](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)** 10BT - Used to train **GPT2**. This dataset is extremely large; **do not attempt to download it as raw `.txt` files**. Instead, use the `**ingest_fineweb.py**` script to download and store it as 100 **pre-tokenized shards** for efficient loading.

### Tokenization

Transformers operate on **integer token IDs**, not raw text. Tokenization maps text to a sequence of token IDs.

- **Character-level tokenizer** (`custom_tokenizers.py`): vocabulary equals the number of unique characters in the corpus (e.g., 65 on Tiny Shakespeare). Useful for quick experiments and architecture validation.

- **Subword/BPE tokenizer** (e.g., tiktoken): The vocabulary size is typically in the tens of thousands (e.g., GPT-2’s tokenizer has 50,257 tokens). Subword tokenization compresses text **more efficiently** than character-level tokenization, producing shorter sequences for the same text length.

**Guideline**:

- For fast **functional pretraining tests **→ use character-level tokenization.
- For **realistic pretraining **→ use BPE tokenization.

**Further reading**: Karpathy’s [Let's build the GPT Tokenizer](https://www.youtube.com/watch?v=zduSFxRajkE&list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ&index=9) video on BPE is an excellent introduction to BPE.

### Traininig / Validation Splits

After tokenization, the dataset is split into training and validation subsets.

- Small corpora like Tiny Shakespeare: `train_val_split = 0.9` → 90% train, 10% val.
- Large corpora like EduFineWEB: **pre‑tokenized shards** , keep **one or more held‑out shards for validation** (e.g., the last shard). Ensure the validation shard(s) are never used for training.

### DataLoaders

**DataLoaders** handle the conversion of **tokenized text into batches** for training and validation.
They support both:

- Loading from **raw text** (tokenized at runtime).
- Loading from **pre-tokenized shards** (faster and memory-efficient for large datasets).

The relevant DataLoader implementations are located in the training scripts.

### Batch Generation

Once the dataset is tokenized and split:

1. For each split (train/validation), batches of token sequences are sampled.
2. Each sequence is paired with its shifted version to form input–target pairs:
- xb → input tokens to the transformer.
- yb → target tokens (the expected next token for each position).
3. A batch contains multiple such sequences, processed in parallel.

Batch parameters:

- batch_size → number of sequences per batch.
- seq_size → number of tokens in each sequence.

**Example illustration:**

<p align="center">
  <img src="https://raw.githubusercontent.com/iriacardiel/playAttention/master/media/batch_generation.png">
</p>

During **training**, a random batch is drawn from the training split at each step.
During **validation**, batches are drawn from the validation split.

> Note: When training on multiple GPUs, Data Parallelism ensures that each process receives unique, non-overlapping batches for efficiency. However, this does not randomize the batches across processes. Keep this in mind for reproducibility and shuffling strategies.

## Embeddings

Once a batch of token IDs is extracted for a training step, transformations must be applied to convert token IDs into feature vectors usable by the model.

The simplest transformation is **one-hot** encoding. However, this approach produces sparse vectors with very high dimensionality, making it **computationally inefficient**: inefficiency comes from both memory (huge vector size) and compute (matrix multiplications with mostly zeros).

Instead, each token ID is projected into a lower-dimensional **embedding space** of size `n_embd`. 

This is done through an Embedding Layer with learnable parameters.

<p align="center">
  <img src="https://raw.githubusercontent.com/iriacardiel/playAttention/master/media/embedding_process.png">
</p>

Pure embeddings alone do not capture token order. For that reason, an additional **positional encoding** step is applied so that the model can incorporate this information.

The first two layers of the model are declared as:

```python
self.wte = nn.Embedding(config.vocab_size, config.n_embd) # wte: word token embedding - Token ID -> embedding vector
self.wpe = nn.Embedding(config.seq_size, config.n_embd) # wpe: word position embedding - Position -> embedding vector
```      

## MultiHeadAttention

Self-attention lets each token build a context-aware representation by attending to all other tokens in the sequence.  

### Single Head of Self-Attention  
Each token is first transformed into three vectors:  
- **Query (Q):** “What am I looking for?”  
- **Key (K):** “What do I contain?”  
- **Value (V):** “What should I contribute if I’m relevant?”  

The steps are:  
1. **Attention scores:** Compute \( Q K^\top \) — a measure of how much each token attends to every other token.  
2. **Causal mask:** Prevent a token from attending to future tokens (important in autoregressive models).  
3. **Softmax normalization:** Convert scores into attention weights.  
4. **Weighted sum:** Multiply attention weights by \( V \) to produce the updated representation for each token.

---

### Why Multiple Heads?
A single head can only learn one type of relationship at a time. Multiple heads allow the model to attend to different aspects of the sequence in parallel:  
- **Head 1:** Syntactic patterns (e.g., subject–verb agreement)  
- **Head 2:** Semantic associations (e.g., synonyms, related concepts)  
- **Head 3:** Positional/nearby context  
- **Head 4+:** Long-range dependencies or rare patterns  

Each head uses its own learnable Q, K, V projections and works in a lower-dimensional subspace of the embedding.  

---

### Putting It Together  
1. Split the input embeddings into \( h \) smaller sets of dimensions (one per head).  
2. Apply self-attention independently in each head.  
3. **Concatenate** the outputs from all heads.  
4. Apply a final **linear projection** back to the original embedding size \( n_{\text{embd}} \).  

This design lets the model capture richer and more diverse patterns than a single head could manage.


<p align="center">
  <img src="https://raw.githubusercontent.com/iriacardiel/playAttention/master/media/attention.png">
</p>


### Implenetation of MultiHeadAttention class in `model_gpt.py`

```python
class AttentionHead(nn.Module):

    def __init__(self, config: ModelConfig):
        super().__init__()
        head_size = config.n_embd // config.n_head # head_size is a divisor of n_embd, the embedding dimension

        # Linear transformations for Q, K, V (no bias needed)
        self.key = nn.Linear(config.n_embd, head_size, bias=False) 
        self.query = nn.Linear(config.n_embd, head_size, bias=False) 
        self.value = nn.Linear(config.n_embd, head_size, bias=False)
        
        # Causal mask: lower triangular matrix prevents looking at future tokens
        self.register_buffer('causal_mask', torch.tril(torch.ones(config.seq_size, config.seq_size)))
        
        # Dropout layer for regularization 
        self.dropout = nn.Dropout(config.dropout) 

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        
        B,T,C = x.shape # B: batch size, T: sequence length, C: head size
        
        # Compute Q, K, V projections
        k = self.key(x) # (B,T,C)
        q = self.query(x) # (B,T,C)
        v = self.value(x) # (B,T,C)

        # Compute attention scores ("affinities") between query and key vectors
        scores = q @ k.transpose(-2,-1) # (B,T,C) @ (B, C, T) --> (B,T,T) # dot product between query and key vectors
        
        # Scale by sqrt(head_size) to prevent large values that cause vanishing gradients
        scores = scores * C ** -0.5 # Scale the scores by the square root of the embedding dimension to prevent large values that can lead to numerical instability
        
        # Apply causal masking (set future positions to -inf). only for decoder self-attention, which needs to be autoregressive
        scores = scores.masked_fill(
            self.causal_mask[:T,:T] == 0, 
            float('-inf')
        )
        
        # Attention scores are normalized to probabilities
        attention_weights = torch.functional.F.softmax(scores, dim=-1)
        
        # Dropout for regularization
        attention_weights = self.dropout(attention_weights)

        # Apply attention to values: weighted sum of the value vectors
        out = attention_weights @ v  # (B,T,T) @ (B,T,C) --> (B,T,C)
        
        return out

class MultiHeadAttention(nn.Module):

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        assert config.n_embd % config.n_head == 0, "Embedding dimension must be divisible by number of heads"
        
        # Multiple attention heads operating in parallel

        self.heads = nn.ModuleList([
            AttentionHead(config)
            for _ in range(config.n_head)
        ])

        # Project concatenated heads back to embedding dimension
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        
        # Dropout layer for regularization
        self.dropout = nn.Dropout(config.dropout) 

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Run all heads in parallel and concatenate outputs
        head_outputs = [h(x) for h in self.heads] # List of outputs from each head, each of shape (B,T,C)
        out = torch.cat(head_outputs, dim=-1) # (B, T, n_embd)
        
        # Project back to embedding dimension
        out = self.c_proj(out) 

        # Apply dropout for regularization
        out = self.dropout(out) 
        
        return out

```
### Implenetation of MultiHeadAttention class in `model_gpt2.py`

#### Optimized implementation 

Same algorithm as the original GPT, but more efficient. Number of heads works as a new batch dimension. Optimized for training on GPUs, where we can use the efficient matrix multiplication operations. Mathematically equivalent to implementing each Head separately and concatenating.

```python

class MultiHeadAttention(nn.Module):
    
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        assert config.n_embd % config.n_head == 0, "Embedding dimension must be divisible by number of heads"
        
        # Multiple attention heads operating in parallel: key, query, value projections for all heads, but in a batch
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd) # 3 because we have query, key, and value. This replaces the three linear layers for each Q,K,V


        # Project concatenated heads back to embedding dimension
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        self.c_proj.CUSTOM_SCALE_INIT = 1 # New! Custom initialization scale to control standard deviation growth inside the residual stream: 1:18:00 https://www.youtube.com/watch?v=l8pRSuU81PU&t=123s

        # not really a bias, more of a mask, but following the OpenAI/HF naming though, necessary only for the non-flash attention
        if not self.config.flash_attention:
            self.register_buffer("bias", torch.tril(torch.ones(config.seq_size, config.seq_size)).view(1, 1, config.seq_size, config.seq_size))

    def forward(self, x):

        B,T,C = x.size() # batch size, sequence length, embedding dimensionallity (n_embd)
        # calculate query, key, value for all heads in a batch and move head forward to be the batch dimnension
        # nh is "number of heads", hs is "head size", and C (number of channels) is nh *hs = n_embd
        # e.g. in GPT-2, n_embd = 768, n_head = 12, so hs = 64
        qkv = self.c_attn(x) # this is a linear layer that takes the input x and projects it to 3 * n_embd
        q, k, v = qkv.split(self.config.n_embd, dim = 2) # split the output into three parts: query, key, value
        k = k.view(B, T, self.config.n_head, C // self.config.n_head).transpose(1, 2) # reshape k to (B, n_head, T, hs)
        q = q.view(B, T, self.config.n_head, C // self.config.n_head).transpose(1, 2) # reshape q to (B, n_head, T, hs)
        v = v.view(B, T, self.config.n_head, C // self.config.n_head).transpose(1, 2) # reshape v to (B, n_head, T, hs)

        if self.config.flash_attention: # New! Use Flash Attention for faster training: https://arxiv.org/abs/2205.14135
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            # attention (materializes the large (T,T) matrix for all the queries and keys)
            att = (q@k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1))) # (B, n_head, T, T)
            att = att.masked_fill(self.bias[:,:,:T,:T] == 0, float('-inf'))
            att = F.softmax(att, dim=-1)
            y = att @ v # (B, n_head, T, hs)
            
        y = y.transpose(1, 2).contiguous().view(B, T, C) # re-assemble  all head outputs side by side 
        # output projection
        y = self.c_proj(y) # (B, T, C)
        
        return y 
```

#### Flash Attention 

Flash Attention is a memory-efficient attention mechanism that reduces the memory footprint and computational cost of the attention operation. It achieves this by using a more efficient algorithm for computing the attention scores and applying them to the value vectors.

## Feed Forward - Position-wise feedforward network.

After attention has gathered information from different positions, a feed-forward network processes this information for each position independently. It's a simple MLP that:
    
1. Expands the representation to a larger dimension (4x is standard)
2. Applies non-linear activation (ReLU in GPT, GeLU in GPT2)
3. Projects back to the original dimension
    
This allows the model to perform complex computations on the attention output and introduces non-linearity that's crucial for learning complex patterns.

### Implenetation of FeedForward module in `model_gpt.py`

Architecture: Linear -> ReLU -> Linear

<p align="center">
  <img src="https://raw.githubusercontent.com/iriacardiel/playAttention/master/media/feedforward_relu.png">
</p>

```python
class FeedForward(nn.Module):
   
    def __init__(self, config: ModelConfig):
        super().__init__()
        
        hidden_size = 4 * config.n_embd                      # Standard transformer uses 4x expansion
        self.c_fc = nn.Linear(config.n_embd, hidden_size)    # Linear layer to expand to larger dimension
        self.relu = nn.ReLU()                                # Activation function (ReLU)
        self.c_proj = nn.Linear(hidden_size, config.n_embd)  # Linear layer to project back to embedding dimension
        self.dropout = nn.Dropout(config.dropout)            # Dropout for regularization

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        
        x = self.c_fc(x)
        x = self.relu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        
        return x
```

### Implenetation of FeedForward module in `model_gpt2.py`

Architecture: Linear -> GeLU -> Linear

<p align="center">
  <img src="https://raw.githubusercontent.com/iriacardiel/playAttention/master/media/feedforward_gelu.png">
</p>


```python
class FeedForward(nn.Module):
   
    def __init__(self, config: ModelConfig):
        super().__init__()
        
        hidden_size = 4 * config.n_embd                      # Standard transformer uses 4x expansion
        self.c_fc = nn.Linear(config.n_embd, hidden_size)    # Linear layer to expand to larger dimension
        self.relu = nn.ReLU()                                # Activation function (ReLU)
        self.c_proj = nn.Linear(hidden_size, config.n_embd)  # Linear layer to project back to embedding dimension
        self.dropout = nn.Dropout(config.dropout)            # Dropout for regularization

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        
        x = self.c_fc(x)
        x = self.relu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        
        return x
```

**Why GeLU?** --> [ReLU vs. GeLU](https://medium.com/better-ml/relu-vs-gelu-d322422f5147)

## Transformer block: MHA + Feedforward

 The complete transformer block includes the Multi-head attention module concatenated with the Feed-forward module. Each of these is preceded by a LayerNorm (pre-norm architecture).
    
1. LayerNorm -> Multi-Head Attention -> Residual Connection
2. LayerNorm -> Feed-Forward Network (MLP) -> Residual Connection
    
Key Components:
- Pre-LayerNorm: Normalizes inputs before each sub-layer (more stable training)
- Residual Connections: Allow gradients to flow directly, enabling deep networks
- Multi-Head Attention: Allows tokens to communicate with each other
- Feed-Forward: Processes the attended information
    
Why Pre-LayerNorm?
- Original transformers used Post-LayerNorm (after residual connection)
- Pre-LayerNorm has been shown to be more stable and easier to train
- It helps with gradient flow in deep networks

<p align="center">
  <img src="https://raw.githubusercontent.com/iriacardiel/playAttention/master/media/transformer_block.png">
</p>

```python
class TransformerBlock(nn.Module):

    def __init__(self, config: ModelConfig):
        super().__init__()
        
        self.ln_1 = nn.LayerNorm(config.n_embd)              # Pre-Norm
        self.attn = MultiHeadAttention(config)               # Multi-Head Causal Self-Attention
        self.ln_2 = nn.LayerNorm(config.n_embd)              # Pre-Norm
        self.mlp = FeedForward(config)                       # Feedforward (MLP)

    def forward(self,  x: torch.Tensor) -> torch.Tensor:
        
        # Multi-Head Causal Self-Attention with Pre-Norm and Skip Connection
        x = x + self.attn(self.ln_1(x))
        
        # Feedforward (MLP) with Pre-Norm and Skip Connection
        x = x + self.mlp(self.ln_2(x))          
           
        return x
```

## LLM Head


<p align="center">
  <img src="https://raw.githubusercontent.com/iriacardiel/playAttention/master/media/llm_head.png">
</p>

**1. Projection from hidden states to vocabulary**

- Input: `x` has shape `(B, T, n_embd)`.
- lm_head maps embeddings to logits over the vocabulary.
- Output: `(B, T, vocab_size)`.

```python
self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
...

# Linear layer to project the embeddings to the vocabulary size
logits = self.lm_head(x) # (B,T,vocab_size)
```

**2. Focus on the last type step**

```python
logits = logits[:, -1, :] # (B, vocab_size) 
```
- Only the **last token's prediction** is needed for next token generation.

**3. Convert logits to probabilities**
```python
probs = F.softmax(logits, dim = 1) # (B, vocab_size)
```
- Converts tokens to a **probability distribution**.

**4. Restrict to top-k candidates**
```python
topk_probs, topk_indices = torch.topk(probs, 50, dim=-1)  # Get top 50 probabilities and indices
```
- Keeps only the **top 50** most probable tokens.
- Shapes:
    - topk_probs: `(B,50)`
    - topk_indices: `(B, 50)`

**5. Sample from the top-k**

```python
ix = torch.multinomial(topk_probs, num_samples=1, generator=sample_rgn)  

```
- Randomly selects **one** token index (relative to top-k list) based on probabilities. Shape `(B,1)`.

**6. Map to actual vocabulary index**

```python
idx_next = torch.gather(topk_indices, -1, ix) # Gather the corresponding token indices based on the sampled probabilities
```
- Converts the sampled position to the real **vocabulary ID**.

**7. Append token to sequence**

```python   
idx = torch.cat((idx, idx_next), dim = 1) # (B, T+1)
```
- **Adds** the **predicted** token to the **existing sequence** for the next iteration.


# Final Model


<p align="center">
  <img src="https://raw.githubusercontent.com/iriacardiel/playAttention/master/media/transformers_schema.png">
</p>

```python
class GPTModel(nn.Module):
    """
    GPT Language Model.
    
    Architecture Overview:
    =====================
    
    1. Token Embedding: Converts token IDs to dense vectors
    2. Positional Embedding: Adds position information to each token
    3. Transformer Blocks: Stack of attention + feed-forward layers
    4. Layer Normalization: Final normalization before output
    5. Language Modeling Head: Projects to vocabulary size for next-token prediction
    
    Key Concepts:
    - Autoregressive: Predicts next token based on previous tokens
    - Causal: Cannot look at future tokens during training
    - Transformer: Uses attention mechanism for token interactions
    """
    def __init__(self, config: ModelConfig):
        super().__init__()
        
        self.config = config
        
        self.wte = nn.Embedding(config.vocab_size, config.n_embd) # Token ID -> embedding vector
        self.wpe = nn.Embedding(config.seq_size, config.n_embd) # Position -> embedding vector
       
        self.transformer_blocks = nn.Sequential(*[
            TransformerBlock(config) 
            for _ in range(config.n_layer)
        ]) # Stack of n_layer transformer blocks
        
        self.ln_f = nn.LayerNorm(config.n_embd)                                         # Final normalization 
        
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)                   # Project to vocabulary 
        
        # New! Init params
        #self.apply(self._init_weights) # 1:15:00 at Karpathy's video: https://www.youtube.com/watch?v=l8pRSuU81PU&t=2383s
 
    # New! Init params    
    def _init_weights(self, module):
        """Initialize weights of the model."""
        raise NotImplementedError("Weight initialization is not implemented yet for GPT.")

    def forward(self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass through the model.
        
        Args:
            idx: Input token indices, shape (batch_size, sequence_length)
            targets: Target token indices for loss calculation, shape (batch_size, sequence_length)
        
        Returns:
            logits: Predicted token probabilities, shape (batch_size, sequence_length, vocab_size)
            loss: Cross-entropy loss if targets provided, None otherwise
        """
        
        B,T = idx.shape # B: batch size, T: sequence length
        assert T <= self.config.seq_size, f"Cannot forward sequence of length {T}, block size is only {self.config.seq_size}"
        
        # Create embeddings for the input tokens and add positional embeddings
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device) # position indices
        pos_emb = self.wpe(pos) # position embeddings (T, n_embd)
        tok_emb = self.wte(idx) # token embeddings (B,T, n_embd)

        x = tok_emb + pos_emb # (B, T, n_embd)
        
        # Pass through the transformer blocks
        x = self.transformer_blocks(x) # (B, T, n_embd)
        
        # Final layer normalization
        x = self.ln_f(x) # (B,T,n_embd) Layer normalization for the final output 
        
        # Linear layer to project the embeddings to the vocabulary size
        logits = self.lm_head(x) # (B,T,vocab_size)

        # Calculate loss if targets provided (for training). For inference, no need to calculate loss
        loss = None
        if targets is not None:
            B, T, C = logits.shape
            logits_flat = logits.view(B * T, C)
            targets_flat = targets.view(B * T)
            loss = F.cross_entropy(logits_flat, targets_flat)
        
        return logits, loss
    
    @classmethod
    def from_pretrained(cls, model_type: str):
        """
        Loads the GPT-2 model weights from huggingface
        """
        raise NotImplementedError("Loading from pretrained weights is not yet implemented for GPT.")
    
    
    def generate(self, idx: torch.Tensor, max_new_tokens: int, ddp_rank: int, device: torch.device) -> torch.Tensor:
        """
        Generate new tokens autoregressively in all the batch dimensions
        (BxT) --> BxT+1, BxT+2, BxT+3, ...., BxT+max_new_tokens
        
        Process:
        1. Take current sequence
        2. Get predictions for next token
        3. Sample from the probability distribution
        4. Append to sequence
        5. Repeat
        
        Note: We crop the input to seq_size to respect the model's context window.
        
        Args:
            idx: Starting context, shape (batch_size, current_length)
            max_new_tokens: Number of tokens to generate
        
        Returns:
            Generated sequence, shape (batch_size, current_length + max_new_tokens)
        """
        sample_rgn = torch.Generator(device=device)  # Create a random number generator for sampling, to avoid using the global random state and affect the training process
        sample_rgn.manual_seed(42 + ddp_rank)  # Seed the random number generator with the current step for reproducibility
        with torch.no_grad():  # Disable gradient calculation for inference
            for _ in range(max_new_tokens):
                # Crop input sequence to maximum context length
                idx_cropped = idx[:, -self.config.seq_size:] # (B, T) 
                
                # Get predictions
                logits, _ = self(idx_cropped) # (B, T, vocab_size)
                
                # Focus on the last time step (next token prediction)
                logits = logits[:, -1, :] # (B, vocab_size) 

                # Convert to probabilities
                probs = F.softmax(logits, dim = 1) # (B, vocab_size)

                # Sample next token
                topk_probs, topk_indices = torch.topk(probs, 50, dim=-1)  # Get top 50 probabilities and indices
                ix = torch.multinomial(topk_probs, num_samples=1, generator=sample_rgn)  # Select a token from the top 50 probabilities (B, 1)
                idx_next = torch.gather(topk_indices, -1, ix) # Gather the corresponding token indices based on the sampled probabilities

                
                # Append to sequence
                idx = torch.cat((idx, idx_next), dim = 1) # (B, T+1)
                
            return idx
```

```python
class GPT2Model(nn.Module):
    """
    GPT-2 Language Model.
    
    Architecture Overview:
    =====================
    
    1. Token Embedding: Converts token IDs to dense vectors
    2. Positional Embedding: Adds position information to each token
    3. Transformer Blocks: Stack of attention + feed-forward layers
    4. Layer Normalization: Final normalization before output
    5. Language Modeling Head: Projects to vocabulary size for next-token prediction
    
    Key Concepts:
    - Autoregressive: Predicts next token based on previous tokens
    - Causal: Cannot look at future tokens during training
    - Transformer: Uses attention mechanism for token interactions
    """
    def __init__(self, config: ModelConfig):
        super().__init__()
        
        self.config = config
        
        self.transformer = nn.ModuleDict(dict(
            
            wte = nn.Embedding(config.vocab_size, config.n_embd), # Token ID -> embedding vector
            wpe = nn.Embedding(config.seq_size, config.n_embd), # Position -> embedding vector
            h = nn.ModuleList([
                TransformerBlock(config) 
                for _ in range(config.n_layer)
                ]),
            ln_f = nn.LayerNorm(config.n_embd)
        )) # Stack of n_layer transformer blocks
        
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)                   # Project to vocabulary 
    
        # NEW! Weight sharing scheme: tie the input and output embeddings
        self.transformer.wte.weight = self.lm_head.weight # 1:06:32 at Karpathy's video: https://www.youtube.com/watch?v=l8pRSuU81PU&t=2383s
    
        # New! Init params
        self.apply(self._init_weights) # 1:15:00 at Karpathy's video: https://www.youtube.com/watch?v=l8pRSuU81PU&t=2383s
   
    # New! Init params    
    def _init_weights(self, module):
        """Initialize weights of the model."""

        if isinstance(module, nn.Linear):
            std = 0.02
            if hasattr(module, 'CUSTOM_SCALE_INIT'):
                std *= (2*self.config.n_layer)**-0.5 # the 2 comes for the 2 times residual connections occur 
            torch.nn.init.normal_(module.weight, mean = 0.0, std = std)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean = 0.0, std = 0.02)
 
    def forward(self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass through the model.
        
        Args:
            idx: Input token indices, shape (batch_size, sequence_length)
            targets: Target token indices for loss calculation, shape (batch_size, sequence_length)
        
        Returns:
            logits: Predicted token probabilities, shape (batch_size, sequence_length, vocab_size)
            loss: Cross-entropy loss if targets provided, None otherwise
        """
        
        B,T = idx.shape # B: batch size, T: sequence length
        assert T <= self.config.seq_size, f"Cannot forward sequence of length {T}, block size is only {self.config.seq_size}"
        
        # Create embeddings for the input tokens and add positional embeddings
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device) # position indices
        pos_emb = self.transformer.wpe(pos) # position embeddings (T, n_embd)
        tok_emb = self.transformer.wte(idx) # token embeddings (B,T, n_embd)

        x = tok_emb + pos_emb # (B, T, n_embd)
        
        # Pass through the transformer blocks
        for block in self.transformer.h:
            x = block(x)
            
        # Final layer normalization
        x = self.transformer.ln_f(x) # (B,T,C)
        
        # Linear layer to project the embeddings to the vocabulary size
        logits = self.lm_head(x) # (B,T,vocab_size)

        # Calculate loss if targets provided (for training). For inference, no need to calculate loss
        loss = None
        if targets is not None:
            B, T, C = logits.shape
            logits_flat = logits.view(B * T, C)
            targets_flat = targets.view(B * T)
            loss = F.cross_entropy(logits_flat, targets_flat)
        
        return logits, loss
    
    @classmethod
    def from_pretrained(cls, model_type: str):
        """
        Loads the GPT-2 model weights from huggingface
        """
        assert model_type in {'gpt2', 'gpt2-medium', 'gpt2-large', 'gpt2-xl'}, "Model type must be one of: gpt2, gpt2-medium, gpt2-large, gpt2-xl"
        print("loading weights from huggingface pretrained gpt: %s" % model_type)
        
        # n_layer, n_head, n_embd are determined by the model_type
        config_args = {
            'gpt2':        {'n_layer': 12, 'n_head': 12, 'n_embd': 768},
            'gpt2-medium': {'n_layer': 24, 'n_head': 16, 'n_embd': 1024},
            'gpt2-large':  {'n_layer': 36, 'n_head': 20, 'n_embd': 1280},
            'gpt2-xl':     {'n_layer': 48, 'n_head': 25, 'n_embd': 1600}
        }[model_type]
        
        config_args['vocab_size'] = 50257 # GPT-2 uses a fixed vocabulary size
        config_args['seq_size'] = 1024 # GPT-2 uses a fixed sequence length
        # create a from-scratch initialized minGPT model

        config = GPT2Config(**config_args)
        model = GPT2Model(config)

        sd = model.state_dict()
        sd_keys = sd.keys()
        sd_keys = [k for k in sd_keys if not k.endswith('.attn.bias')] # discard this mask / buffer, it is not needed
        
        # init huggingface/transformers model
        model_hf = GPT2LMHeadModel.from_pretrained(model_type)
        sd_hf = model_hf.state_dict()
        
        # copy while ensuring all of the parameters are aligned and match in names and shapes
        sd_keys_hf = sd_hf.keys()
        sd_keys_hf = [k for k in sd_keys_hf if not k.endswith('.attn.masked_bias')]  # ...
        sd_keys_hf = [k for k in sd_keys_hf if not k.endswith('.attn.bias')] # ...
        
        transposed = ['attn.c_attn.weight', 'attn.c_proj.weight', 'mlp.c_fc.weight', 'mlp.c_proj.weight']
        # Basically the openai checkpoints use a "Conv1D" module, but we only want to use a vanilla ...
        # this means that we have to transpose these weights to match when we import them
        assert len(sd_keys_hf) == len(sd_keys), "Mismatch in number of keys between HF and our model"
        for k in sd_keys_hf:
            if any(k.endswith(w) for w in transposed):
                # special treatment for the Conv1D weights we need to transpose
                assert sd_hf[k].shape[::-1] == sd[k].shape, f"Shape mismatch for {k}"
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k].t()) # transpose 
            else:
                # vanilla copy over the other parameters
                assert sd_hf[k].shape == sd[k].shape, f"Shape mismatch for {k}"
                with torch.no_grad():
                    sd[k].copy_(sd_hf[k])
        return model
    
    
    def generate(self, idx: torch.Tensor, max_new_tokens: int, ddp_rank: int, device: torch.device) -> torch.Tensor:
        """
        Generate new tokens autoregressively in all the batch dimensions
        (BxT) --> BxT+1, BxT+2, BxT+3, ...., BxT+max_new_tokens
        
        Process:
        1. Take current sequence
        2. Get predictions for next token
        3. Sample from the probability distribution
        4. Append to sequence
        5. Repeat
        
        Note: We crop the input to seq_size to respect the model's context window.
        
        Args:
            idx: Starting context, shape (batch_size, current_length)
            max_new_tokens: Number of tokens to generate
        
        Returns:
            Generated sequence, shape (batch_size, current_length + max_new_tokens)
        """
        sample_rgn = torch.Generator(device=device)  # Create a random number generator for sampling, to avoid using the global random state and affect the training process
        sample_rgn.manual_seed(42 + ddp_rank)  # Seed the random number generator with the current step for reproducibility
        with torch.no_grad():  # Disable gradient calculation for inference
            for _ in range(max_new_tokens):
                # Crop input sequence to maximum context length
                idx_cropped = idx[:, -self.config.seq_size:] # (B, T) 
                
                # Get predictions
                logits, _ = self(idx_cropped) # (B, T, vocab_size)
                
                # Focus on the last time step (next token prediction)
                logits = logits[:, -1, :] # (B, vocab_size) 

                # Convert to probabilities
                probs = F.softmax(logits, dim = 1) # (B, vocab_size)

                # Sample next token
                topk_probs, topk_indices = torch.topk(probs, 50, dim=-1)  # Get top 50 probabilities and indices
                ix = torch.multinomial(topk_probs, num_samples=1, generator=sample_rgn)  # Select a token from the top 50 probabilities (B, 1)
                idx_next = torch.gather(topk_indices, -1, ix) # Gather the corresponding token indices based on the sampled probabilities

                
                # Append to sequence
                idx = torch.cat((idx, idx_next), dim = 1) # (B, T+1)
                
            return idx
```

# GPU Use

## Monitor your GPU:

If you have a GPU available, use the following command to get the details about its use:

```
watch -n 0.5 nvidia-smi
```

<p align="center">
  <img src="https://raw.githubusercontent.com/iriacardiel/playAttention/master/media/nvidia-smi-screenshot.png">
</p>

For example in the image above:

- There is 1 GPU with name **NVIDIA L40-48Q**, refered as cuda:0.
- The Memory-Usage rises to **4309 MiB** over the **49152 MiB** available.
- The GPU-Utilization over time is of **94%**.
- The open process is listed in the bottom with PID **1023015**, and as we can see it is taking all the memory consumed.

This log refreshes every 0.5 seconds.


## Data types and Resource Consumption

When training models, the choice of data type significantly impacts both performance and resource consumption. Common data types include:

- **float32 (FP32)**: Standard data type for most deep learning tasks. Provides high precision but **consumes more memory** and computational resources.
- **float16 (FP16)**: Also known as half-precision, it **reduces memory usage and speeds up computation**, especially on GPUs with **Tensor Core support**. However, it may lead to numerical instability in some cases.
- **bfloat16 (BF16)**: A variant of FP16 with a wider range for the exponent, making it more **robust** for training large models while **retaining the memory and speed benefits of FP16**.

Using lower-precision data types like **FP16 or BF16 can significantly reduce memory consumption** and improve **training speed**, especially for large-scale models. However, careful implementation is required to avoid precision-related issues.

<p align="center">
  <img src="https://raw.githubusercontent.com/iriacardiel/playAttention/master/media/NVIDIA-A100-details.png">
</p>

## Tensor Cores (only implemented in `training-gpt2.py`)

### Why Use Tensor Cores?

Tensor Cores are specialized hardware units in modern NVIDIA GPUs designed to speed up matrix operations, which are essential for deep learning. They work best with mixed-precision training. This approach makes training faster and more efficient while maintaining accuracy. 

<p align="center">
  <img src="https://raw.githubusercontent.com/iriacardiel/playAttention/master/media/tensor-cores.png">
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/iriacardiel/playAttention/master/media/tensor-cores-2.png">
</p>

### How it works?

_WIP_


### Example Usage

To activate Tensor Cores in PyTorch, you can set the float32 matrix multiplication precision to 'high' if your GPU supports it. This is done with the following command at the beginning of your training script:

```python
# Activate Tensor Cores
torch.set_float32_matmul_precision('high')
```

## Automatic Mixed Precision (Autocast) (only implemented in `training-gpt2.py`)


Automatic Mixed Precision (AMP) is a feature in PyTorch that automatically selects the appropriate precision (e.g., FP16 or FP32) for each operation during training.

### Why Use Automatic Mixed Precision?

Automatic Mixed Precision (AMP) is a feature in PyTorch that automatically selects the appropriate precision (e.g., FP16 or FP32) for each operation during training. This helps to maximize performance and minimize memory usage without requiring manual changes to the code. By using AMP, you can take advantage of mixed-precision training with minimal effort, as it ensures numerical stability while optimizing GPU utilization.

### How it works? 

https://docs.pytorch.org/tutorials/recipes/recipes/amp_recipe.html

<p align="center">
  <img src="https://raw.githubusercontent.com/iriacardiel/playAttention/master/media/autocast.png">
</p>

### Example Usage
In the training scripts, you can see the use of `torch.autocast`:

```python
# Forward pass optimized for speed
with torch.autocast(device_type=compute_device, dtype=torch.bfloat16 if compute_device == "cuda" else torch.float32): 
        logits, loss = model(xb, yb) 
```

As you can see, the `torch.autocast` context manager is used to wrap the forward pass of the model. This allows PyTorch to automatically handle the precision of the operations, optimizing performance while maintaining accuracy. 

## Torch Compile (only implemented in `training-gpt2.py`)

Torch Compile is a feature in PyTorch that optimizes the execution of your model by reducing unnecessary memory movements and improving computational efficiency. It compiles the entire model into a more efficient representation, minimizing the overhead of Python's dynamic execution.

<p align="center">
  <img src="https://raw.githubusercontent.com/iriacardiel/playAttention/master/media/GPU-memory.png">
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/iriacardiel/playAttention/master/media/GPU-memory-2.png">
</p>

### Why Use Torch Compile?

- **Reduce Memory Movements**: Standard Python code often moves intermediate results between GPU memory (HBM) and GPU cores, which can slow down execution. Torch Compile reduces these memory "trips."
- **Optimize Operations**: By compiling the entire model, Torch Compile can optimize the sequence of operations, making them faster and more efficient.
- **Improve Speed**: With fewer memory movements and optimized operations, training and inference times are significantly reduced.

### How It Works

https://docs.pytorch.org/tutorials/intermediate/torch_compile_tutorial.html

- **CPU vs. GPU Memory**: CPUs communicate with RAM, which is relatively slow but sufficient for their few cores. GPUs, however, have many cores and rely on high-bandwidth memory (HBM) for data movement, which can become a bottleneck.
- **In-Chip Memory**: GPUs also have small, fast memory (e.g., L2 Cache or SRAM) on-chip, which is used for frequently accessed data. Torch Compile helps maximize the use of this in-chip memory.

### Example Usage

To enable Torch Compile in your PyTorch script, you can use the `torch.compile` function:

```python
# Enable Torch Compile
model = torch.compile(model)
```

This will compile your model into an optimized representation, improving performance during training and inference.

## Ugly Numbers

Ugly numbers are those that are not powers of two, such as 50000. In the context of tokenizers, they can lead to inefficiencies in memory usage and computational performance.

To solve this, we can round up ugly numbers like the vocabulary size (50257) to the nearest power of two (50304). This ensures that the model can utilize memory and computational resources more efficiently.

This will add empty tokens to the vocabulary, but it is a common practice in deep learning to ensure that the model can handle the data efficiently. The transformer will learn to drop these tokens probabilistically during training, so they won't affect the model's performance.

## Results

### No training (charlevel tokenizer trained on Tiny Shakespeare dataset with vocab_size = 65):

```

 Eu-a oyihj ldF
;
wA l3tLdo
e eRisN:rAy tl
ItRtk;d hotnw t?ceale D t iwa aoc.enn:ojdro e eee
rrE rdigleuusomg dcEetrll m,NKTtt fl ethWee ZoeZ ls en un,dee n rH tdoettE n, 
r
...
```

### After training on CPU (char level tokenizer trained on Tiny Shakespeare dataset with vocab size = 65):

```

CAMILARET:
Who marry Cadowns a vill to his baffaces one been

Som frink, as cat we their in cornames of love: 'twive a pagenclemad,
And hensm,--

...
```

### Without training (tiktoken tokenizer trained on large dataset with vocab size ~ 50K):

```
! steadfast enforced beginsanguage minimalist unsettlinginese jog�ْ Includes hair ninja GE supplementation Puttingcoll privately brushing NH Grantsiband county girlfriendsbreakerefervd USSRityXPUNEstakingarningmins filmed LearnedMr celebrating fight formulated ariseppy Intel flav melanch Lyon Nguyencup Baghd Devon Venus Brazilpel st wrestling. Sony poweringorniainated265 contrary Nuclear manufacture smartphone pirate endeav Yatesivicche regularsaviour striker threatening stickQuick Flat  ...

```

### After training on CPU (tiktoken tokenizer trained on large dataset with vocab size ~ 50K):

```
ROMEO:
Every son, for you did south off
Dighton in his substitute, to lack
In the dangerous tongue's jade of tears?
Wem is the means!
So they here go; to o'ld say auration of this golden dukes?

PAULINA:
It stands so your.

...
```

