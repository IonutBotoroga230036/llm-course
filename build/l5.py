from nb import md, code

TITLE = "Lesson 5: Self-attention from scratch"

SETUP = [code(r'''
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
torch.manual_seed(0)

text = open("../data/shakespeare.txt", encoding="utf-8").read()
chars = sorted(set(text))
vocab_size = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for ch, i in stoi.items()}

class Head(nn.Module):
    def __init__(self, n_embd, head_size, block_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer("mask", torch.tril(torch.ones(block_size, block_size)))
        self.last_weights = None
    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.query(x), self.key(x), self.value(x)
        scores = q @ k.transpose(-2, -1) / math.sqrt(k.shape[-1])
        scores = scores.masked_fill(self.mask[:T, :T] == 0, float("-inf"))
        w = F.softmax(scores, dim=-1)
        self.last_weights = w.detach()
        return w @ v
''')]

MAIN = [
md(r'''
# Lesson 5: Self-attention from scratch

In 2017 a Google paper called *"Attention Is All You Need"* introduced the **transformer**. Every major LLM since (GPT, Claude, Gemini, Llama) is built on it. Its key ingredient is **self-attention**, and in this lesson you will build it from an empty cell.

Recall the problem from Lesson 4: our MLP glued the context together in fixed positions. Attention instead lets every token **look back at all earlier tokens and decide, based on their content, which ones are useful right now**.

**What you will learn**
1. Attention as a weighted average of earlier tokens
2. The causal mask: why a model must never peek at the future
3. Queries, keys and values, explained without hand-waving
4. Why we divide by the square root of the head size
5. A trained attention head you can *watch* making decisions

**Time:** about 75 minutes, plus homework. This is the most important lesson of the course, so take your time.
'''),
md(r'''
## 1. The simplest version: average the past

Let's start with a dumb but useful idea. To give each token information about what came before, replace it with the **average of itself and all earlier tokens**.

Here's a toy sequence of 4 tokens, each a vector of 2 numbers:
'''),
code(r'''
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
torch.manual_seed(0)

x = torch.tensor([[1.0, 0.0],
                  [0.0, 1.0],
                  [1.0, 1.0],
                  [3.0, 0.0]])
T = x.shape[0]

# slow, obvious way: loop and average
out = torch.zeros_like(x)
for t in range(T):
    out[t] = x[: t + 1].mean(dim=0)
print(out)
'''),
md(r'''
Now the trick that makes transformers fast. That same averaging is **one matrix multiplication** with a lower-triangular weight matrix. Row `t` of the weight matrix says how much token `t` takes from each position.
'''),
code(r'''
weights = torch.tril(torch.ones(T, T))
weights = weights / weights.sum(dim=1, keepdim=True)
print(weights)
print(weights @ x)       # identical to the loop above
'''),
md(r'''
Read the weight matrix row by row. Token 0 can only see itself. Token 3 takes a quarter from each of the four tokens. The zeros above the diagonal are crucial: **a token can never see tokens after it**. During training the model predicts the next token, so if it could see the future it would just copy the answer and learn nothing. This upper triangle of zeros is called the **causal mask**.

## 2. From fixed averages to learned weights

Equal weights are too simple. The word "she" should look hard at the earlier name it refers to, not at every word equally. We want **data-dependent** weights.

The standard trick: start with raw scores, set the future positions to $-\infty$ and apply softmax per row. Softmax turns $-\infty$ into exactly 0, and the remaining weights sum to 1. With all-zero scores we get back the plain average:
'''),
code(r'''
scores = torch.zeros(T, T)
mask = torch.tril(torch.ones(T, T))
scores = scores.masked_fill(mask == 0, float("-inf"))
print(F.softmax(scores, dim=-1))
'''),
md(r'''
So the whole question is: **where do the scores come from?** Answering that is what self-attention does.

## 3. Queries, keys and values

Each token produces three vectors by multiplying its embedding with three learned matrices:

- **Query** (q): "what am I looking for?"
- **Key** (k): "what do I contain?"
- **Value** (v): "what will I hand over if someone picks me?"

The score between token $i$ and token $j$ is the dot product $q_i \cdot k_j$, which is large when what $i$ is looking for matches what $j$ contains. After masking and softmax, each token takes a weighted sum of the **values**.

A library analogy: your query is the question in your head, keys are the titles on the spines, and values are the contents of the books. You compare your question with every title and read mostly from the best matches.

All together:

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}} + \text{mask}\right) V$$

Let's build it step by step on a batch of random token vectors.
'''),
code(r'''
B, T, C = 2, 6, 16      # batch, time (sequence length), channels (embedding size)
head_size = 8
x = torch.randn(B, T, C)

query = nn.Linear(C, head_size, bias=False)
key = nn.Linear(C, head_size, bias=False)
value = nn.Linear(C, head_size, bias=False)

q, k, v = query(x), key(x), value(x)             # each (B, T, head_size)
scores = q @ k.transpose(-2, -1)                 # (B, T, T): every query vs every key
scores = scores / math.sqrt(head_size)           # scaling, explained below
scores = scores.masked_fill(torch.tril(torch.ones(T, T)) == 0, float("-inf"))
w = F.softmax(scores, dim=-1)                    # attention weights
out = w @ v                                      # (B, T, head_size)

print("weights for the first sequence:\n", w[0].detach().round(decimals=2))
print("output shape:", out.shape)
'''),
md(r'''
Each row still sums to 1 and the future is still zero, but the weights are no longer equal. They depend on the content of the tokens. Once trained, the q/k/v matrices learn *what* to look for.

### Why divide by $\sqrt{d_k}$?

A dot product of two random vectors with $d$ entries has a variance of about $d$. With large head sizes the scores get huge, softmax becomes nearly one-hot, and the model can barely learn, because its gradients vanish. Dividing by $\sqrt{d}$ brings the variance back to about 1. You'll measure this yourself in the homework.

## 4. Packaging it: an attention head

Here's the same computation as a reusable module. `register_buffer` stores the mask with the model without making it a trainable weight. We also save the last attention weights so we can look at them later.
'''),
code(r'''
class Head(nn.Module):
    def __init__(self, n_embd, head_size, block_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer("mask", torch.tril(torch.ones(block_size, block_size)))
        self.last_weights = None

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.query(x), self.key(x), self.value(x)
        scores = q @ k.transpose(-2, -1) / math.sqrt(k.shape[-1])
        scores = scores.masked_fill(self.mask[:T, :T] == 0, float("-inf"))
        w = F.softmax(scores, dim=-1)
        self.last_weights = w.detach()
        return w @ v
'''),
md(r'''
## 5. Attention has no sense of order, so add positions

There's a subtle problem. Attention compares contents, but it has no idea *where* tokens are. Shuffle the earlier tokens and the weighted sum is the same. (You'll prove this in the homework.) But order matters a lot in language: "dog bites man" is not "man bites dog".

The fix is a second embedding table, one learned vector per **position** (0, 1, 2, ...), added to the token embedding. Now each input vector carries both "what" and "where".

## 6. A tiny attention language model

Let's train the smallest attention-based language model possible: token embeddings plus position embeddings, one attention head, and a final linear layer to logits. Unlike Lesson 4, it predicts the next character at **every** position in the block at once, which is much more efficient. That's how GPT is trained.
'''),
code(r'''
text = open("../data/shakespeare.txt", encoding="utf-8").read()
chars = sorted(set(text))
vocab_size = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for ch, i in stoi.items()}
data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]

block_size, n_embd = 32, 32

def get_batch(split, batch_size=32):
    d = train_data if split == "train" else val_data
    ix = torch.randint(0, len(d) - block_size - 1, (batch_size,))
    x = torch.stack([d[i:i + block_size] for i in ix])
    y = torch.stack([d[i + 1:i + block_size + 1] for i in ix])   # targets for every position
    return x, y

class TinyAttentionLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, n_embd)
        self.pos = nn.Embedding(block_size, n_embd)
        self.head = Head(n_embd, n_embd, block_size)
        self.out = nn.Linear(n_embd, vocab_size)

    def forward(self, idx):
        B, T = idx.shape
        x = self.tok(idx) + self.pos(torch.arange(T))   # what + where
        x = x + self.head(x)                            # look back at the context
        return self.out(x)                              # (B, T, vocab_size)

model = TinyAttentionLM()
opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
for step in range(2500):
    xb, yb = get_batch("train")
    logits = model(xb)
    loss = F.cross_entropy(logits.view(-1, vocab_size), yb.view(-1))
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 500 == 0 or step == 2499:
        with torch.no_grad():
            vx, vy = get_batch("val", 256)
            v = F.cross_entropy(model(vx).view(-1, vocab_size), vy.view(-1)).item()
        print(f"step {step:4d}  train {loss.item():.3f}  val {v:.3f}")
'''),
md(r'''
(`x = x + self.head(x)` is a **residual connection**: the head *adds* information to each token instead of replacing it. You'll see why that matters in Lesson 6.)

A single attention head already learns. On its own it isn't stronger than the Lesson 4 MLP, since it has only one head and no hidden layer. Lesson 6 stacks the missing pieces on top. But it can do something the MLP can't: **we can watch it decide what to look at**.

## 7. Watching attention

Let's feed in a line of Shakespeare and plot the attention weights. Row = the token doing the looking, column = the token being looked at. Everything above the diagonal is black, thanks to the causal mask.
'''),
code(r'''
s = "ROMEO:\nWhat light through yonder"
idx = torch.tensor([[stoi[c] for c in s]])
with torch.no_grad():
    model(idx)
w = model.head.last_weights[0]

labels = [c if c not in " \n" else ("_" if c == " " else "\\n") for c in s]
plt.figure(figsize=(9, 8))
plt.imshow(w, cmap="magma")
plt.xticks(range(len(s)), labels); plt.yticks(range(len(s)), labels)
plt.xlabel("looked-at token"); plt.ylabel("looking token")
plt.title("Attention weights of the trained head")
plt.colorbar(); plt.show()
'''),
md(r'''
Patterns to look for: most tokens focus sharply on **one or two recent characters**, usually the one just before them, which turns the head into a learned "look back a step" detector. Watch the letters right after a space or line break: several of them look back at that space or `\n`, because knowing "a new word just started" helps predict the next letter. Your exact picture will vary with the random start, but it won't be the uniform average we started with. The head learned, on its own, which earlier characters help predict the next one.

## 8. Multi-head attention

One head can only follow one kind of relationship at a time. Transformers run **several heads in parallel**, each with its own q/k/v matrices, and concatenate their outputs. One head might track "start of the current word", another "the previous line break", another "the last vowel".

Building a `MultiHeadAttention` module is Homework Task 3, and you'll use it in Lesson 6.

## Recap

- Attention is a **weighted average** of earlier tokens, computed as a matrix multiplication.
- The **causal mask** stops tokens from seeing the future.
- **Queries** match against **keys** to produce weights, which mix the **values**.
- Scores are divided by $\sqrt{d_k}$ to keep softmax well-behaved.
- Attention is order-blind, so we add **position embeddings**.
- Several heads in parallel make **multi-head attention**.

**Next lesson:** we stack everything into a real transformer and train your own mini-GPT.
'''),
]

HW = [
(r'''
### Task 1: Build the causal mask yourself
Write `causal_weights(scores)` that takes a square score matrix of shape `(T, T)`, sets every entry **above** the diagonal to $-\infty$ and applies softmax per row. Don't use `torch.tril` this time: build the mask with `torch.arange` and a comparison.

*Hint:* position `j` is in the future of position `i` when `j > i`.
''',
r'''
def causal_weights(scores):
    raise NotImplementedError   # YOUR CODE HERE
''',
r'''
def causal_weights(scores):
    T = scores.shape[0]
    i = torch.arange(T).unsqueeze(1)
    j = torch.arange(T).unsqueeze(0)
    return F.softmax(scores.masked_fill(j > i, float("-inf")), dim=-1)

print(causal_weights(torch.zeros(4, 4)))
''',
r'''
def _t1():
    s = torch.randn(5, 5)
    w = causal_weights(s)
    ref = F.softmax(s.masked_fill(torch.tril(torch.ones(5, 5)) == 0, float("-inf")), dim=-1)
    return torch.allclose(w, ref) and torch.allclose(w.sum(1), torch.ones(5))
check("Task 1: causal mask", _t1)
'''),

(r'''
### Task 2: Why scale by $\sqrt{d}$?
For head sizes `d = 4, 16, 64, 256`, draw 1,000 pairs of random vectors `q` and `k` (`torch.randn(1000, d)`), compute their dot products, and record the variance with and without dividing by `sqrt(d)`. Store the results as `var_raw = {d: ...}` and `var_scaled = {d: ...}`.

Then show what happens to softmax: compare `F.softmax` of 10 random raw scores at `d = 256` with the scaled version. Which one is nearly "one-hot"?
''',
r'''
var_raw, var_scaled = {}, {}   # YOUR CODE HERE
''',
r'''
var_raw, var_scaled = {}, {}
for d in [4, 16, 64, 256]:
    q, k = torch.randn(1000, d), torch.randn(1000, d)
    dots = (q * k).sum(1)
    var_raw[d] = dots.var().item()
    var_scaled[d] = (dots / math.sqrt(d)).var().item()
    print(f"d={d:3d}  raw variance {var_raw[d]:7.1f}   scaled {var_scaled[d]:.2f}")

d = 256
raw = (torch.randn(10, d) * torch.randn(10, d)).sum(1)
print("raw softmax   :", F.softmax(raw, 0).round(decimals=2))
print("scaled softmax:", F.softmax(raw / math.sqrt(d), 0).round(decimals=2))
# Unscaled scores grow with d, so softmax puts nearly all weight on one token (one-hot)
# and the gradients for the others vanish.
''',
r'''check("Task 2: scaling", lambda: var_raw[256] > 100 and all(0.7 < v < 1.4 for v in var_scaled.values()))'''),

(r'''
### Task 3: Multi-head attention
Write `MultiHeadAttention(n_embd, num_heads, block_size)`. It should create `num_heads` copies of `Head`, each with `head_size = n_embd // num_heads`, run them in parallel on the same input, concatenate their outputs along the last dimension, and pass the result through a final `nn.Linear(n_embd, n_embd)` (called the output projection). Input and output shape: `(B, T, n_embd)`.
''',
r'''
class MultiHeadAttention(nn.Module):
    def __init__(self, n_embd, num_heads, block_size):
        super().__init__()
        raise NotImplementedError   # YOUR CODE HERE

    def forward(self, x):
        raise NotImplementedError   # YOUR CODE HERE
''',
r'''
class MultiHeadAttention(nn.Module):
    def __init__(self, n_embd, num_heads, block_size):
        super().__init__()
        hs = n_embd // num_heads
        self.heads = nn.ModuleList([Head(n_embd, hs, block_size) for _ in range(num_heads)])
        self.proj = nn.Linear(n_embd, n_embd)

    def forward(self, x):
        return self.proj(torch.cat([h(x) for h in self.heads], dim=-1))

mha = MultiHeadAttention(32, 4, 16)
print(mha(torch.randn(2, 10, 32)).shape)
''',
r'''
def _t3():
    m = MultiHeadAttention(32, 4, 16)
    out = m(torch.randn(2, 10, 32))
    return out.shape == (2, 10, 32) and len([x for x in m.modules() if isinstance(x, Head)]) == 4
check("Task 3: multi-head attention", _t3)
'''),

(r'''
### Task 4 (challenge): Attention is order-blind
Prove the claim from section 5. Create a `Head` **without** the causal mask effect by using a sequence where you only look at the **last** token's output (the last token can see everyone). Take a random input `x` of shape `(1, 6, 16)`, shuffle the **first 5** tokens, and compare the last token's output before and after. Store `True` in `order_blind` if they match (use `torch.allclose` with `atol=1e-5`).

Then add a position embedding (`nn.Embedding(6, 16)`) to the inputs before the head and show the outputs no longer match. Store that result in `order_aware` (`True` if they now **differ**).
''',
r'''
order_blind = None   # YOUR CODE HERE
order_aware = None   # YOUR CODE HERE
''',
r'''
torch.manual_seed(1)
h = Head(16, 8, 6)
x = torch.randn(1, 6, 16)
perm = torch.cat([torch.randperm(5), torch.tensor([5])])
xs = x[:, perm]
with torch.no_grad():
    order_blind = torch.allclose(h(x)[0, -1], h(xs)[0, -1], atol=1e-5)
    pos = nn.Embedding(6, 16)(torch.arange(6))
    order_aware = not torch.allclose(h(x + pos)[0, -1], h(xs + pos)[0, -1], atol=1e-5)
print("without positions, same output:", order_blind)
print("with positions, output changes:", order_aware)
''',
r'''check("Task 4: order blindness", lambda: order_blind is True and order_aware is True)'''),
]
