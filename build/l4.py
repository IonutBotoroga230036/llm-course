from nb import md, code

TITLE = "Lesson 4: Seeing more context with embeddings"

SETUP = [code(r'''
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
data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]

def get_batch(split, block_size, batch_size=64):
    d = train_data if split == "train" else val_data
    ix = torch.randint(0, len(d) - block_size - 1, (batch_size,))
    x = torch.stack([d[i:i + block_size] for i in ix])
    y = d[ix + block_size]
    return x, y

class MLPLanguageModel(nn.Module):
    def __init__(self, vocab_size, block_size, n_embd=16, n_hidden=200):
        super().__init__()
        self.block_size = block_size
        self.embed = nn.Embedding(vocab_size, n_embd)
        self.hidden = nn.Linear(block_size * n_embd, n_hidden)
        self.out = nn.Linear(n_hidden, vocab_size)
    def forward(self, x):
        e = self.embed(x)
        h = torch.tanh(self.hidden(e.view(e.shape[0], -1)))
        return self.out(h)

@torch.no_grad()
def estimate_val(model, block_size, iters=50):
    model.eval()
    losses = [F.cross_entropy(model(x), y).item()
              for x, y in (get_batch("val", block_size, 512) for _ in range(iters))]
    model.train()
    return sum(losses) / len(losses)

def train_model(model, block_size, steps=3000, lr=3e-3):
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    for _ in range(steps):
        x, y = get_batch("train", block_size)
        loss = F.cross_entropy(model(x), y)
        opt.zero_grad(); loss.backward(); opt.step()
    return estimate_val(model, block_size)
''')]

MAIN = [
md(r'''
# Lesson 4: Seeing more context with embeddings

Our bigram models only ever look at **one** previous character. To predict the letter after `Ro`, it would help a lot to know there was an `R` before the `o`, and even more to know the text was `ROMEO: O Ro`.

In Lesson 1 you saw that counting tables explode as context grows. In this lesson we solve it the way the field did in 2003, with a now-classic paper by Yoshua Bengio and colleagues: give every token a small learned vector called an **embedding**, and feed the embeddings of the last few tokens into a neural network.

This is the first model in the course that is genuinely smarter than counting.

**What you will learn**
1. Embeddings: turning token IDs into learned vectors
2. Building a model with `nn.Module`, the way all PyTorch models are written
3. A proper training setup: mini-batches, the AdamW optimiser, validation tracking
4. How context length changes what a model can learn
5. How to *look inside* a model's embeddings

**Time:** about 60 minutes, plus homework.
'''),
md(r'''
## 1. Data, with context

Same data as before. The new thing is how we build examples. Each input is now a **block** of the previous `block_size` characters, and the target is the character that follows. `get_batch` grabs random blocks from the text, which is also exactly how GPT models are trained.
'''),
code(r'''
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
data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]

def get_batch(split, block_size, batch_size=64):
    d = train_data if split == "train" else val_data
    ix = torch.randint(0, len(d) - block_size - 1, (batch_size,))
    x = torch.stack([d[i:i + block_size] for i in ix])   # (batch, block_size)
    y = d[ix + block_size]                                 # (batch,)
    return x, y

block_size = 8
x, y = get_batch("train", block_size, batch_size=3)
for i in range(3):
    ctx = "".join(itos[int(t)] for t in x[i])
    print(f"context {ctx!r:14} -> next {itos[int(y[i])]!r}")
'''),
md(r'''
## 2. Embeddings

An **embedding** is a lookup table. Every token ID gets its own vector of, say, 16 numbers. At first the numbers are random, and during training they get adjusted like every other weight.

Why bother? Because a vector can say *how tokens relate to each other*. If `a` and `e` behave similarly (both vowels, similar neighbours), training will push their vectors close together. Then whatever the model learns about `a` partly transfers to `e` for free. A counting table can't do that, since every cell is on its own.

PyTorch's `nn.Embedding` is literally a matrix with one row per token:
'''),
code(r'''
embed = nn.Embedding(vocab_size, 16)
print("embedding table shape:", embed.weight.shape)   # 65 tokens x 16 numbers
e = embed(x)
print("batch shape:", x.shape, "-> embedded shape:", e.shape)
'''),
md(r'''
## 3. The model

Our model (Bengio et al., 2003) has three parts:
1. **Embed** each of the 8 context characters into 16 numbers.
2. **Concatenate** them into one long vector (8 x 16 = 128 numbers) and pass it through a **hidden layer** with a `tanh` non-linearity. This is where patterns *across* positions get combined.
3. An **output layer** produces 65 logits, one per possible next character.

In PyTorch every model is a class that inherits from `nn.Module`. You create the layers in `__init__` and describe the computation in `forward`. PyTorch finds all the weights automatically.
'''),
code(r'''
class MLPLanguageModel(nn.Module):
    def __init__(self, vocab_size, block_size, n_embd=16, n_hidden=200):
        super().__init__()
        self.block_size = block_size
        self.embed = nn.Embedding(vocab_size, n_embd)
        self.hidden = nn.Linear(block_size * n_embd, n_hidden)
        self.out = nn.Linear(n_hidden, vocab_size)

    def forward(self, x):                        # x: (B, block_size)
        e = self.embed(x)                        # (B, block_size, n_embd)
        e = e.view(e.shape[0], -1)               # (B, block_size * n_embd)
        h = torch.tanh(self.hidden(e))           # (B, n_hidden)
        return self.out(h)                       # (B, vocab_size) logits

model = MLPLanguageModel(vocab_size, block_size)
n_params = sum(p.numel() for p in model.parameters())
print(f"parameters: {n_params:,}")
'''),
md(r'''
## 4. Training properly

Two upgrades over Lesson 2:

- **AdamW** instead of plain gradient descent. It adapts the step size for each weight automatically and is the optimiser used for almost every LLM. A learning rate around `3e-3` is a good default for small models.
- **Validation tracking** during training, so we can watch for overfitting as it happens. We evaluate on a few large validation batches and average them.

`model.eval()` / `model.train()` switch some layers' behaviour (none in this model, but it's a good habit), and `torch.no_grad()` skips gradient tracking when we only evaluate.
'''),
code(r'''
@torch.no_grad()
def estimate_val(model, block_size, iters=50):
    model.eval()
    losses = [F.cross_entropy(model(x), y).item()
              for x, y in (get_batch("val", block_size, 512) for _ in range(iters))]
    model.train()
    return sum(losses) / len(losses)

opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
train_hist, val_hist = [], []

for step in range(4000):
    x, y = get_batch("train", block_size)
    loss = F.cross_entropy(model(x), y)
    opt.zero_grad()
    loss.backward()
    opt.step()
    train_hist.append(loss.item())
    if step % 500 == 0 or step == 3999:
        v = estimate_val(model, block_size)
        val_hist.append((step, v))
        print(f"step {step:4d}  train {loss.item():.3f}  val {v:.3f}")
'''),
code(r'''
smooth = torch.tensor(train_hist).view(-1, 100).mean(1)
plt.plot(range(50, 4000, 100), smooth, label="train (smoothed)")
plt.plot(*zip(*val_hist), marker="o", label="validation")
plt.axhline(2.46, color="grey", linestyle="--", label="bigram model (Lesson 2)")
plt.xlabel("step"); plt.ylabel("loss"); plt.legend(); plt.show()
'''),
md(r'''
The validation loss drops well below the bigram line from Lesson 2. Seeing 8 characters instead of 1 makes a clear difference, and the train and validation curves stay close, so the model is learning general patterns rather than memorising.

## 5. Generating text

To generate, we keep a sliding window of the last `block_size` characters. We predict one character, append it, slide the window forward and repeat. To get started, we pad the beginning with newlines.
'''),
code(r'''
@torch.no_grad()
def generate(model, length=400, start="\n"):
    ctx = [stoi["\n"]] * (model.block_size - len(start)) + [stoi[c] for c in start]
    out = list(start)
    for _ in range(length):
        x = torch.tensor([ctx[-model.block_size:]])
        probs = F.softmax(model(x), dim=-1)
        nxt = torch.multinomial(probs, 1).item()
        ctx.append(nxt)
        out.append(itos[nxt])
    return "".join(out)

print(generate(model, start="ROMEO:"))
'''),
md(r'''
Compare this with the bigram output from Lessons 1 and 2. Far more real words, more believable names and speaker lines. It still doesn't make sense, but it's clearly learning the *shape* of Shakespeare.

## 6. Looking inside: what did the embeddings learn?

Each character now has a 16-dimensional vector. We can't picture 16 dimensions, but we can squash them down to 2 with a technique called PCA (principal component analysis) and plot them. Characters that the model treats similarly should land near each other.
'''),
code(r'''
W = model.embed.weight.detach()
W = W - W.mean(0)
U, S, V = torch.pca_lowrank(W, q=2)
xy = W @ V[:, :2]

plt.figure(figsize=(9, 7))
for i, ch in itos.items():
    if ch.isalpha() or ch in " .,!?:":
        colour = "tab:red" if ch.lower() in "aeiou" else ("tab:blue" if ch.isupper() else "tab:grey")
        plt.text(xy[i, 0], xy[i, 1], "_" if ch == " " else ch, color=colour, fontsize=12)
plt.xlim(xy[:, 0].min() - 0.3, xy[:, 0].max() + 0.3)
plt.ylim(xy[:, 1].min() - 0.3, xy[:, 1].max() + 0.3)
plt.title("Character embeddings (red = vowels, blue = uppercase)")
plt.show()
'''),
md(r'''
Typically you'll see vowels grouping together and uppercase letters separating from lowercase, with punctuation off to one side. (Your exact picture depends on the random start.) **Nobody told the model what a vowel is.** It discovered these categories because they help predict the next character. This is the same phenomenon behind the famous word-embedding result, king minus man plus woman is close to queen.

## 7. The limits of this design

This model is a big step up, but it has a structural problem. The hidden layer has *separate* weights for each position in the context. The meaning of "an `e` three steps back" is learned separately from "an `e` two steps back". To see 1,000 characters back, the hidden layer would need 1,000 x 16 inputs, and the knowledge would be spread thinly across positions.

What we really want is a mechanism that can look at *any* earlier token and decide, based on content, which ones matter right now. That mechanism is called **attention**, and it's the heart of the transformer.

## Recap

- **Embeddings** give every token a learned vector, so similar tokens can share knowledge.
- Models are written as `nn.Module` classes with `__init__` and `forward`.
- **AdamW** plus mini-batches plus validation tracking is the standard training setup.
- More context means better predictions, but this architecture scales poorly.

**Next lesson:** self-attention from scratch.
'''),
]

HW = [
(r'''
### Task 1: How much does context help?
Train three models with `block_size` = 1, 3 and 8 (use `train_model` from the setup cell below, 3000 steps each). Store the validation losses in a dict `ctx_results = {1: ..., 3: ..., 8: ...}` and draw a bar chart. Does going from 3 to 8 help as much as going from 1 to 3?

*The helper `train_model(model, block_size)` is defined below the tasks, in the cell marked "helper". Run it first.*
''',
r'''
ctx_results = {}   # YOUR CODE HERE
''',
r'''
ctx_results = {}
for bs in [1, 3, 8]:
    torch.manual_seed(0)
    m = MLPLanguageModel(vocab_size, bs)
    ctx_results[bs] = train_model(m, bs)
    print(f"block_size {bs}: val {ctx_results[bs]:.3f}")
plt.bar([str(k) for k in ctx_results], ctx_results.values())
plt.xlabel("block size"); plt.ylabel("val loss"); plt.ylim(1.5, 2.6); plt.show()
# Going from 1 to 3 gives the biggest jump; each extra character helps a bit less.
''',
r'''check("Task 1: context length", lambda: set(ctx_results) == {1, 3, 8} and ctx_results[1] > ctx_results[3] > ctx_results[8])'''),

(r'''
### Task 2: Count the parameters by hand
Write a function `count_params(vocab_size, block_size, n_embd, n_hidden)` that returns the number of parameters of `MLPLanguageModel` using only arithmetic (no PyTorch). Remember that each `nn.Linear` has a weight matrix **and** a bias vector. Check it against PyTorch's count. Which part of the model holds most of the parameters?
''',
r'''
def count_params(vocab_size, block_size, n_embd, n_hidden):
    raise NotImplementedError   # YOUR CODE HERE
''',
r'''
def count_params(vocab_size, block_size, n_embd, n_hidden):
    embed = vocab_size * n_embd
    hidden = block_size * n_embd * n_hidden + n_hidden
    out = n_hidden * vocab_size + vocab_size
    return embed + hidden + out

print(count_params(vocab_size, 8, 16, 200))
# The hidden layer is the biggest part: 8 * 16 * 200 = 25,600 weights.
''',
r'''
def _t2():
    m = MLPLanguageModel(vocab_size, 5, n_embd=10, n_hidden=50)
    return count_params(vocab_size, 5, 10, 50) == sum(p.numel() for p in m.parameters())
check("Task 2: count parameters", _t2)
'''),

(r'''
### Task 3: A deeper model
Create `DeepMLP`: the same as `MLPLanguageModel` but with **two** hidden layers of 200 units (each followed by `tanh`). Train it with `block_size = 8` using `train_model` and store its validation loss in `deep_val`. Is it better than the one-hidden-layer model? Is the difference worth the extra parameters?
''',
r'''
class DeepMLP(nn.Module):
    pass   # YOUR CODE HERE

deep_val = None
''',
r'''
class DeepMLP(nn.Module):
    def __init__(self, vocab_size, block_size, n_embd=16, n_hidden=200):
        super().__init__()
        self.block_size = block_size
        self.embed = nn.Embedding(vocab_size, n_embd)
        self.h1 = nn.Linear(block_size * n_embd, n_hidden)
        self.h2 = nn.Linear(n_hidden, n_hidden)
        self.out = nn.Linear(n_hidden, vocab_size)
    def forward(self, x):
        e = self.embed(x)
        h = torch.tanh(self.h1(e.view(e.shape[0], -1)))
        h = torch.tanh(self.h2(h))
        return self.out(h)

torch.manual_seed(0)
deep = DeepMLP(vocab_size, 8)
deep_val = train_model(deep, 8)
print(f"deep model val {deep_val:.3f}  ({sum(p.numel() for p in deep.parameters()):,} params)")
# Usually slightly better. Depth helps, but the real bottleneck is how context is used,
# which is what attention fixes in the next lesson.
''',
r'''check("Task 3: deeper model", lambda: deep_val is not None and deep_val < 2.2)'''),

(r'''
### Task 4 (challenge): Nearest neighbours in embedding space
Write `nearest(ch, model, k=3)` that returns the `k` characters whose embedding vectors are most similar to `ch`'s embedding, using **cosine similarity** (`F.cosine_similarity`). Exclude `ch` itself. Try it on `"a"`, `"T"` and `"!"`. Do the neighbours make sense?
''',
r'''
def nearest(ch, model, k=3):
    raise NotImplementedError   # YOUR CODE HERE
''',
r'''
def nearest(ch, model, k=3):
    W = model.embed.weight.detach()
    sims = F.cosine_similarity(W[stoi[ch]].unsqueeze(0), W, dim=1)
    sims[stoi[ch]] = -2.0
    return [itos[int(i)] for i in sims.topk(k).indices]

for c in ["a", "T", "!"]:
    print(c, "->", nearest(c, deep))
''',
r'''check("Task 4: nearest neighbours", lambda: len(nearest("a", MLPLanguageModel(vocab_size, 8), 3)) == 3 and "a" not in nearest("a", MLPLanguageModel(vocab_size, 8), 3))'''),
]

# helper cell shown to students (before tasks)
HELPER = code(r'''
# helper: trains a model for a number of steps and returns its validation loss
def train_model(model, block_size, steps=3000, lr=3e-3):
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    for _ in range(steps):
        x, y = get_batch("train", block_size)
        loss = F.cross_entropy(model(x), y)
        opt.zero_grad(); loss.backward(); opt.step()
    return estimate_val(model, block_size)
''')
