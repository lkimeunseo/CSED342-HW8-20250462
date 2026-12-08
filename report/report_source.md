---
title: "CSED342 Assignment 8: Implementing a GPT Language Model"
author: "STUDENT_NAME (STUDENT_ID)"
date: "December 2026"
geometry: margin=2.2cm
fontsize: 11pt
---

# Problem 1. Understanding Transformer

## 1a. Self-attention

Each input token embedding $x_i$ is projected by three learned matrices into a **Query** $q_i=x_iW_Q$, a **Key** $k_i=x_iW_K$ and a **Value** $v_i=x_iW_V$. The Query says "what am I looking for?", the Key says "what do I offer to be matched against?", and the Value is "the information I pass on if I am selected".

1. **Scores.** For every pair of positions we take the dot product $q_i\cdot k_j$, giving the matrix $QK^\top$. A large value means token $j$ is relevant to token $i$.
2. **Scaling.** We divide by $\sqrt{d_k}$. A dot product of $d_k$ roughly independent components has variance proportional to $d_k$, so without scaling the scores grow with $d_k$, the softmax saturates and its gradients vanish.
3. **Softmax.** Each row is normalised with softmax, giving attention weights $\alpha_{ij}\ge 0$ with $\sum_j\alpha_{ij}=1$.
4. **Weighted sum.** The output for token $i$ is $\sum_j \alpha_{ij}v_j$, i.e. a convex combination of the Value vectors. Tokens with high weight contribute more. In matrix form this is $\mathrm{softmax}(QK^\top/\sqrt{d_k})V$.

## 1b. Multi-head attention and masked attention

**Multiple heads.** A single attention map can only express one weighting of the context per position. With $h$ heads, each head has its own $W_Q,W_K,W_V$ (in a lower dimension $d_k=d/h$) and can specialise in a different relation (for example a neighbouring token, a syntactic partner or a rare-word cue). The head outputs are concatenated and mixed by an output projection. The total cost is about the same as one full-width head.

**Causal mask.** For the three tokens *I, like, cats*:

| Token | Can attend to |
|---|---|
| I | I |
| like | I, like |
| cats | I, like, cats |

**Why mask the future.** In next-token prediction the target at position $i$ is the token at $i+1$. If position $i$ could see later tokens, it could simply copy the answer, so the training loss would be trivially low and the model would learn nothing useful. At generation time the future tokens do not exist yet, so the training condition must match the generation condition. The mask sets future scores to $-\infty$ before softmax, so their weights are exactly zero.

## 1c. Positional encoding and text generation

**Why positions are needed.** Self-attention is permutation-equivariant: it treats its input as a set, because the score between two tokens depends only on their embeddings. "dog bites man" and "man bites dog" would receive the same representations up to reordering. Adding a positional encoding (here a learned embedding per position) injects order information.

**Generation.** Given a prompt of token ids:

1. Feed the current sequence (cropped to the last 128 tokens) through embeddings, positional embeddings and the Transformer blocks.
2. Take the hidden vector of the **last** position. The final linear layer (unembedding) maps this 256-dimensional vector to 512 scores (logits), one per vocabulary token. (Here its weights are tied to the token embedding.)
3. Softmax turns the scores into a distribution. A token is chosen (argmax for greedy decoding, or sampling with temperature/top-$k$).
4. Append the chosen token to the sequence and repeat until the desired length is reached.

# Problem 2. Implementation

## What was implemented (`model.py`)

* **2a Masked multi-head attention.** `scores = q @ k^T / sqrt(head_dim)`, then `masked_fill(~mask, -inf)`, softmax over the key dimension, attention dropout, and `weights @ v`. No prebuilt attention function is used.
* **2b Transformer block.** Post-norm "Add & Norm" as in the lecture: `x = ln_1(x + attn(x))`, then `x = ln_2(x + mlp(x))`. This matches the provided parameter count (4,902,400), which has no final LayerNorm.
* **2c GPT forward.** Sum of token and positional embeddings, dropout, the six blocks in order, then `lm_head` to obtain logits of shape (B, T, 512) without softmax.
* **2d Loss.** `F.cross_entropy` over the flattened logits and targets.
* **2e Generation.** Run the model on the cropped context, take the logits at the last position, choose the token with `select_next_token`, and concatenate it to `idx`.

**Tests.** `python -m unittest discover -s tests -v` ran 8 tests, all passed.

## Results

Training command: `python train.py --out runs/baseline --device auto` (batch size 16, 5,000 steps, CPU run). Best checkpoint chosen by validation loss.

| Model | Validation PPL | Test PPL | Parameters |
|---|---|---|---|
| Baseline (Problem 2) | 8.18 | 8.06 | 4,902,400 |

## Generated example

Command: `python sample.py --checkpoint runs/baseline/best.pt --prompt "Once upon a time"`

```
Once upon a time, there was a little girl named Timmy. Timmy loved going with her toys in the toyard. One day, Timmy's mommy zased her hands and said to the sky.

"Hello, you can I have dirt. What are your hot?" her mom said, "I will be careful. They are not teasty. You will not go to the park. We too, Sat are bad. And you d
```

## Discussion

The model reaches validation PPL 8.18 and test PPL 8.06 (4.90M parameters), down from about 563 at initialisation (close to the vocabulary size of 512), and the validation/test gap is small, so there is no sign of overfitting in 5,000 steps.

*Does well:* the output is grammatical at the sentence level in many places, it uses the TinyStories style (a child character, simple verbs, "One day", dialogue with quotation marks), and it keeps a name (Timmy) across several sentences.

*Does not do well:* it produces non-words such as "zased", "toyard" and "teasty", since a 512-token BPE vocabulary makes words out of many small pieces and a small model sometimes combines them wrongly. It also drifts quickly in meaning (a girl named Timmy, an incoherent dialogue) and has no long-range plot. Greedy decoding was used, and training was short, so longer training or a larger model would likely improve coherence. The run was done on CPU, in about 50 minutes.

# References

[1] CSED342 Artificial Intelligence, Transformer lecture slides.
[2] A. Vaswani et al. *Attention Is All You Need*, 2017.
[3] A. Radford et al. *Language Models are Unsupervised Multitask Learners*, 2019.
