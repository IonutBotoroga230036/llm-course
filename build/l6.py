from nb import md, code

TITLE = "Lesson 6: Build and train your own mini-GPT"

MODEL_CODE = r'''
class Head(nn.Module):
    def __init__(self, n_embd, head_size, block_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer("mask", torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.query(x), self.key(x), self.value(x)
        scores = q @ k.transpose(-2, -1) / math.sqrt(k.shape[-1])
        scores = scores.masked_fill(self.mask[:T, :T] == 0, float("-inf"))
        return F.softmax(scores, dim=-1) @ v


class MultiHeadAttention(nn.Module):
    def __init__(self, n_embd, n_head, block_size):
        super().__init__()
        hs = n_embd // n_head
        self.heads = nn.ModuleList([Head(n_embd, hs, block_size) for _ in range(n_head)])
        self.proj = nn.Linear(n_embd, n_embd)

    def forward(self, x):
        return self.proj(torch.cat([h(x) for h in self.heads], dim=-1))


class FeedForward(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, n_embd, n_head, block_size, residual=True):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = MultiHeadAttention(n_embd, n_head, block_size)
        self.ln2 = nn.LayerNorm(n_embd)
        self.ffwd = FeedForward(n_embd)
        self.residual = residual

    def forward(self, x):
        if self.residual:
            x = x + self.attn(self.ln1(x))    # tokens talk to each other
            x = x + self.ffwd(self.ln2(x))    # each token thinks on its own
        else:
            x = self.attn(self.ln1(x))
            x = self.ffwd(self.ln2(x))
        return x


class MiniGPT(nn.Module):
    def __init__(self, vocab_size, block_size=64, n_embd=64, n_head=4, n_layer=3, residual=True):
        super().__init__()
        self.block_size = block_size
        self.tok_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head, block_size, residual) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.tok_emb(idx) + self.pos_emb(torch.arange(T, device=idx.device))
        x = self.blocks(x)
        logits = self.lm_head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.shape[-1]), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0):
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -self.block_size:])
            probs = F.softmax(logits[:, -1, :] / temperature, dim=-1)
            idx = torch.cat([idx, torch.multinomial(probs, 1)], dim=1)
        return idx
'''

DATA_CODE = r'''
text = open("../data/shakespeare.txt", encoding="utf-8").read()
chars = sorted(set(text))
vocab_size = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for ch, i in stoi.items()}
encode = lambda s: [stoi[c] for c in s]
decode = lambda ids: "".join(itos[int(i)] for i in ids)
data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]

def get_batch(split, block_size=64, batch_size=32):
    d = train_data if split == "train" else val_data
    ix = torch.randint(0, len(d) - block_size - 1, (batch_size,))
    x = torch.stack([d[i:i + block_size] for i in ix])
    y = torch.stack([d[i + 1:i + block_size + 1] for i in ix])
    return x, y

@torch.no_grad()
def estimate_loss(model, iters=20):
    model.eval()
    out = {}
    for split in ["train", "val"]:
        out[split] = sum(model(*get_batch(split, model.block_size, 64))[1].item() for _ in range(iters)) / iters
    model.train()
    return out

def train(model, steps, lr=3e-3, log_every=None):
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    hist = []
    for step in range(steps):
        xb, yb = get_batch("train", model.block_size)
        _, loss = model(xb, yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if log_every and (step % log_every == 0 or step == steps - 1):
            l = estimate_loss(model)
            hist.append((step, l["train"], l["val"]))
            print(f"step {step:5d}  train {l['train']:.3f}  val {l['val']:.3f}")
    return hist
'''

IMPORTS = r'''
import math, time
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
torch.manual_seed(1337)
'''

SETUP = [code(IMPORTS + DATA_CODE + MODEL_CODE + r'''
model = MiniGPT(vocab_size)
train(model, 2000)
''')]

MAIN = [
md(r'''
# Lesson 6: Build and train your own mini-GPT

This is it. In five lessons you built every piece of a modern language model: tokens, embeddings, the training loop, attention. Now we assemble them into a **transformer**, the architecture behind GPT, Claude and Gemini, and train it on Shakespeare on your own laptop.

Your mini-GPT is the same design as GPT-2, just much smaller. The difference between yours and the real thing is mostly scale: more layers, wider vectors, more data and more compute. The ideas are identical.

**What you will learn**
1. The transformer block: attention, feed-forward, residual connections, layer norm
2. How a full GPT is wired together
3. Training a real transformer and reading its loss curves
4. Generating text with temperature
5. What separates your model from GPT-4, and where to go next

**Time:** about 90 minutes including training, plus homework.

> **Training time:** about 2 to 6 minutes on a typical laptop CPU. If you have an NVIDIA GPU with CUDA installed, it is much faster.
'''),
md(r'''
## 1. Setup

Same data and batching as Lesson 5: every position in a block predicts its next character.
'''),
code(IMPORTS + DATA_CODE + r'''
print("vocab size:", vocab_size, "  train tokens:", len(train_data))
'''),
md(r'''
## 2. The four new ingredients

A transformer is a **stack of identical blocks**. Each block contains:

**1. Multi-head self-attention.** Tokens look at earlier tokens and gather information (Lesson 5). Think of it as the *communication* step.

**2. A feed-forward network.** A small two-layer MLP applied to each token separately. After gathering information, each token *thinks* about what it collected. It expands to 4x the width, applies a GELU non-linearity, and projects back. Most of a large LLM's parameters, and much of its stored knowledge, live in these layers.

**3. Residual connections.** Instead of `x = layer(x)`, we write `x = x + layer(x)`. Each layer *adds* an update to a running stream of information, called the **residual stream**, instead of replacing it. This gives gradients a direct highway back to the early layers, which is what makes deep networks trainable at all. (Homework Task 4 lets you remove them and watch training suffer.)

**4. Layer normalisation.** Before each sub-layer, we rescale every token's vector to have mean 0 and variance 1. This keeps the numbers in a healthy range as they flow through many layers.

Here's the full model, with each piece as its own small class. Read it top to bottom. You'll recognise almost every line.
'''),
code(MODEL_CODE),
md(r'''
Notice how `MiniGPT.forward` reads like a summary of the whole course:
1. token embeddings + position embeddings (Lessons 4 and 5)
2. a stack of transformer blocks (attention from Lesson 5, plus the new pieces)
3. a final layer norm and a linear layer to logits over the vocabulary (Lesson 2)
4. cross-entropy loss (Lesson 1)

And `generate` is the same predict, sample, append loop you wrote in Lesson 1.

## 3. How big is it?
'''),
code(r'''
model = MiniGPT(vocab_size)
n_params = sum(p.numel() for p in model.parameters())
print(f"MiniGPT parameters: {n_params:,}")
print(f"GPT-2 small:        124,000,000")
print(f"Llama 3 70B:     70,000,000,000")
'''),
md(r'''
About 160 thousand parameters, roughly a thousand times smaller than GPT-2. Small enough to train on a CPU in minutes, big enough to learn real structure.

Before training, let's check the starting loss. With random weights it should be close to $\log(65) \approx 4.17$, the "random guessing" baseline from Lesson 1. This is a sanity check that real ML engineers always run.
'''),
code(r'''
print(estimate_loss(model))
print("expected about", round(math.log(vocab_size), 2))
'''),
md(r'''
## 4. Train it

The training loop is the one from Lesson 4, inside the `train` helper defined in the setup cell. Run the cell and watch both losses fall. Grab a coffee, since this takes a few minutes on a CPU.
'''),
code(r'''
t0 = time.time()
hist = train(model, steps=2000, log_every=250)
print(f"\ntraining took {time.time() - t0:.0f} seconds")
'''),
code(r'''
steps, tr, va = zip(*hist)
plt.plot(steps, tr, marker="o", label="train")
plt.plot(steps, va, marker="o", label="validation")
plt.axhline(2.46, color="grey", linestyle="--", label="bigram (Lessons 1 and 2)")
plt.xlabel("step"); plt.ylabel("loss"); plt.legend(); plt.title("Your mini-GPT learning Shakespeare")
plt.show()
'''),
md(r'''
Your transformer should end up well below the bigram line and below the Lesson 4 MLP. Train and validation stay close, so it's learning patterns, not memorising lines.

## 5. Let it write
'''),
code(r'''
start = torch.tensor([encode("ROMEO:\n")])
print(decode(model.generate(start, 500)[0]))
'''),
md(r'''
Take a moment with that output. It formats speaker names in capitals followed by a colon, writes lines of roughly verse length, spells most words correctly and even produces some grammar-like structure. Every single one of those skills was learned from raw characters, by a model you wrote yourself, using an algorithm (predict the next token, measure the loss, follow the gradient) you now understand completely.

It won't make sense, though. Making sense takes many more parameters, much more data and much longer training. That gap is a matter of scale, not of new ideas.

### Temperature

Remember temperature from Lesson 1? Low temperatures make the model more careful and repetitive, high temperatures more creative and chaotic.
'''),
code(r'''
for t in [0.5, 1.0, 1.5]:
    print(f"===== temperature {t} =====")
    print(decode(model.generate(start, 200, temperature=t)[0]))
    print()
'''),
md(r'''
## 6. Your model vs. the real thing

What separates your mini-GPT from a modern frontier model?

| | Your mini-GPT | Modern LLMs |
|---|---|---|
| Tokens | characters (65) | BPE, 32k to 200k tokens (Lesson 3) |
| Parameters | ~160 thousand | billions to trillions |
| Context length | 64 characters | 100k+ tokens |
| Training data | 1 MB of Shakespeare | many terabytes of text |
| Training compute | minutes on a laptop | months on thousands of GPUs |
| Positions | learned embeddings | rotary embeddings (RoPE) |
| After pre-training | nothing | instruction tuning and RLHF to become a helpful assistant |

The core loop is the same. A base model like yours only *continues* text. ChatGPT-style assistants are base models that were then fine-tuned on conversations and trained with human feedback to answer questions helpfully.

## Congratulations

You've built a GPT from an empty notebook: a tokenizer, embeddings, attention, a transformer and a full training loop. Most people who use LLMs every day couldn't explain how one works. You can now build one.

**Where to go next**
- Finish the homework below, especially Task 4 (residual connections).
- Make your model bigger: try `n_layer=6, n_embd=128` if you have a GPU.
- Train it on different text: song lyrics, your own writing, code, another language.
- Swap the character tokens for your BPE tokenizer from Lesson 3.
- Read the original transformer paper, *Attention Is All You Need* (Vaswani et al., 2017). It will make sense now.
'''),
]

HW = [
(r'''
### Task 1: Top-k sampling
Temperature isn't the only trick. **Top-k sampling** keeps only the `k` most likely next tokens, sets all other logits to $-\infty$, then samples. Write `generate_topk(model, idx, max_new_tokens, k)` and generate 300 characters with `k=5`. Compare with normal sampling. Does it make fewer spelling mistakes?
''',
r'''
@torch.no_grad()
def generate_topk(model, idx, max_new_tokens, k=5):
    raise NotImplementedError   # YOUR CODE HERE
''',
r'''
@torch.no_grad()
def generate_topk(model, idx, max_new_tokens, k=5):
    for _ in range(max_new_tokens):
        logits, _ = model(idx[:, -model.block_size:])
        logits = logits[:, -1, :]
        kth = torch.topk(logits, k).values[:, -1, None]
        logits = logits.masked_fill(logits < kth, float("-inf"))
        idx = torch.cat([idx, torch.multinomial(F.softmax(logits, -1), 1)], dim=1)
    return idx

print(decode(generate_topk(model, torch.tensor([encode("ROMEO:\n")]), 300, k=5)[0]))
# Usually fewer misspellings, since very unlikely characters can never be picked.
''',
r'''
def _t1():
    out = generate_topk(model, torch.tensor([encode("A")]), 30, k=1)
    out2 = generate_topk(model, torch.tensor([encode("A")]), 30, k=1)
    return out.shape == (1, 31) and torch.equal(out, out2)   # k=1 is deterministic
check("Task 1: top-k sampling", _t1)
'''),

(r'''
### Task 2: Where do the parameters live?
Write `param_breakdown(model)` that returns a dict with the number of parameters in four groups: `"embeddings"` (token + position), `"attention"`, `"feedforward"` and `"other"` (layer norms and the final `lm_head`). Plot it as a bar chart. Which group is biggest in your mini-GPT?

*Hint:* loop over `model.named_parameters()` and check the names for `"emb"`, `"attn"` and `"ffwd"`.
''',
r'''
def param_breakdown(model):
    raise NotImplementedError   # YOUR CODE HERE
''',
r'''
def param_breakdown(model):
    groups = {"embeddings": 0, "attention": 0, "feedforward": 0, "other": 0}
    for name, p in model.named_parameters():
        if "emb" in name: groups["embeddings"] += p.numel()
        elif "attn" in name: groups["attention"] += p.numel()
        elif "ffwd" in name: groups["feedforward"] += p.numel()
        else: groups["other"] += p.numel()
    return groups

b = param_breakdown(model)
print(b)
plt.bar(b.keys(), b.values()); plt.ylabel("parameters"); plt.show()
# The feed-forward layers are the biggest group (about twice the attention), as in real LLMs.
''',
r'''check("Task 2: parameter breakdown", lambda: sum(param_breakdown(model).values()) == sum(p.numel() for p in model.parameters()) and max(param_breakdown(model), key=param_breakdown(model).get) == "feedforward")'''),

(r'''
### Task 3: Save and load your model
Training takes minutes, so you don't want to repeat it every time. Save your trained model's weights to `"minigpt.pt"` with `torch.save(model.state_dict(), ...)`. Then create a **fresh** `MiniGPT`, load the weights with `load_state_dict`, and store it in `loaded`. Verify that both models give exactly the same logits for the same input.
''',
r'''
loaded = None   # YOUR CODE HERE
''',
r'''
torch.save(model.state_dict(), "minigpt.pt")
loaded = MiniGPT(vocab_size)
loaded.load_state_dict(torch.load("minigpt.pt"))
loaded.eval(); model.eval()
x = torch.tensor([encode("To be, or not")])
print(torch.equal(model(x)[0], loaded(x)[0]))
model.train()
''',
r'''
def _t3():
    x = torch.tensor([encode("Hello there")])
    with torch.no_grad():
        return loaded is not None and torch.allclose(model(x)[0], loaded(x)[0])
check("Task 3: save and load", _t3)
'''),

(r'''
### Task 4 (challenge): Why residual connections matter
`MiniGPT` accepts `residual=False`, which turns `x = x + layer(x)` into `x = layer(x)`. Train two fresh models with `n_layer=6` for 800 steps each, one with and one without residual connections (use `train(m, 800)`, then `estimate_loss(m)["val"]`). Store the two validation losses in `val_with_residual` and `val_without_residual`.

Which trains better? In a comment, explain in your own words why the "highway" for gradients matters more as you add layers.
''',
r'''
val_with_residual = None      # YOUR CODE HERE
val_without_residual = None   # YOUR CODE HERE
''',
r'''
torch.manual_seed(0)
m1 = MiniGPT(vocab_size, n_layer=6, residual=True)
train(m1, 800)
val_with_residual = estimate_loss(m1)["val"]

torch.manual_seed(0)
m2 = MiniGPT(vocab_size, n_layer=6, residual=False)
train(m2, 800)
val_without_residual = estimate_loss(m2)["val"]

print(f"with residual:    {val_with_residual:.3f}")
print(f"without residual: {val_without_residual:.3f}")
# Without residuals, the gradient has to pass through every layer's transformation on its
# way back, and it shrinks or distorts at each step, so early layers barely learn. With
# residuals, x + layer(x) gives the gradient a direct path to every layer.
''',
r'''check("Task 4: residual connections", lambda: val_with_residual is not None and val_with_residual < val_without_residual)'''),
]
