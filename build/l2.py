from nb import md, code

TITLE = "Lesson 2: From counting to learning"

SETUP = [code(r'''
import torch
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
xs, ys = train_data[:-1], train_data[1:]
vx, vy = val_data[:-1], val_data[1:]
''')]

MAIN = [
md(r'''
# Lesson 2: From counting to learning

In Lesson 1 we built a language model by **counting**. It worked, but counting hits a wall fast: a model that looks at 10 previous characters would need a table with $65^{10}$ cells.

The way out is to stop *storing* every pattern and start *learning* a function that predicts the next token. That function is a **neural network**, and the way it learns is **gradient descent**.

In this lesson we rebuild the exact same bigram model as a tiny neural network and train it ourselves, step by step. It will end up at almost the same loss as the counting table, and that's the point. Once you trust that the learning machinery finds the right answer on a problem you already understand, you can scale it up to problems counting can't touch.

**What you will learn**
1. PyTorch tensors, the building block of every LLM
2. Logits, softmax and cross-entropy
3. Gradient descent: the training loop at the heart of all of deep learning
4. Train/validation splits, and why you never judge a model on its training data

**Time:** about 60 minutes, plus homework.
'''),
md(r'''
## 1. Setup and data

Same Shakespeare, same character vocabulary as Lesson 1. This time we store the encoded text as a PyTorch **tensor**. Think of a tensor as a NumPy array that can also compute gradients for you and run on a GPU.

We also split the data. The model trains on the first 90% and we test it on the last 10%, text it has **never seen**. That tells us whether it actually learned patterns or just memorised.
'''),
code(r'''
import torch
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
print("train tokens:", len(train_data), " val tokens:", len(val_data))
print(data[:20])
'''),
md(r'''
## 2. The training examples

A bigram training example is a pair: **input** = current character, **target** = next character. Shifting the text by one gives us every pair at once:
'''),
code(r'''
xs = train_data[:-1]   # inputs
ys = train_data[1:]    # targets: the character right after each input
vx, vy = val_data[:-1], val_data[1:]

for i in range(5):
    print(f"input {itos[int(xs[i])]!r:6} -> target {itos[int(ys[i])]!r}")
'''),
md(r'''
## 3. The model: one table of numbers, learned

Our network is as small as a network can be. It's a single weight matrix `W` of shape `(65, 65)`. To predict, we take the row of `W` for the current character. That row holds 65 raw scores called **logits**, one per possible next character.

Logits can be any number, positive or negative. To turn them into probabilities we use **softmax**:

$$\text{softmax}(z)_i = \frac{e^{z_i}}{\sum_j e^{z_j}}$$

Exponentiating makes everything positive, and dividing by the sum makes it add up to 1. That's the same "normalise each row" step from Lesson 1, done in a differentiable way.

We start `W` with small random numbers, so the model starts out knowing nothing.
'''),
code(r'''
W = torch.randn(vocab_size, vocab_size) * 0.01
W.requires_grad_(True)   # "please track gradients for this tensor"

logits = W[xs[:4]]                 # look up rows for the first 4 inputs
probs = F.softmax(logits, dim=1)   # turn each row into probabilities
print(probs.shape)                 # 4 examples, 65 probabilities each
print(probs[0].sum())              # sums to 1
'''),
md(r'''
## 4. The loss, again

Same loss as Lesson 1: the average negative log-probability of the *correct* next character. PyTorch has it built in as `F.cross_entropy`, which takes the raw logits and does the softmax internally (more stably than doing it yourself).

With random weights, every next character is roughly equally likely, so the loss should start near $\log(65) \approx 4.17$.
'''),
code(r'''
loss = F.cross_entropy(W[xs], ys)
print("Starting loss:", loss.item())
'''),
md(r'''
## 5. Gradient descent

Here is the core idea of all of deep learning, in four steps:

1. **Forward**: compute the loss with the current weights.
2. **Backward**: ask PyTorch "if I nudge each weight up a tiny bit, does the loss go up or down, and by how much?" That answer is the **gradient**, and `loss.backward()` computes it for all 4,225 weights at once.
3. **Update**: move every weight a small step *against* its gradient, downhill: `W -= learning_rate * W.grad`.
4. Repeat.

Picture standing on a foggy hillside, trying to reach the valley. You can't see the valley, but you can feel which way the ground slopes under your feet. Take a step downhill. Repeat. That's gradient descent.

To keep it fast, each step uses a random **mini-batch** of 4,096 examples instead of all million.
'''),
code(r'''
W = (torch.randn(vocab_size, vocab_size) * 0.01).requires_grad_(True)
learning_rate = 50.0
losses = []

for step in range(300):
    ix = torch.randint(0, len(xs), (4096,))       # random mini-batch
    loss = F.cross_entropy(W[xs[ix]], ys[ix])    # 1. forward
    W.grad = None
    loss.backward()                              # 2. backward
    with torch.no_grad():
        W -= learning_rate * W.grad              # 3. update
    losses.append(loss.item())
    if step % 50 == 0:
        print(f"step {step:3d}  loss {loss.item():.3f}")

plt.plot(losses)
plt.xlabel("training step"); plt.ylabel("loss"); plt.title("Training loss")
plt.show()
'''),
md(r'''
The curve drops fast and then flattens out. That flat part means the model has found (almost) the bottom of the valley.

*Why is the learning rate so large (50)?* Each weight here only gets a tiny gradient, because every row is only used by one input character. Bigger networks in later lessons use much smaller rates with a smarter optimiser called Adam. You'll explore learning rates yourself in the homework.

## 6. Did it actually learn?

Two checks. First, the **validation loss** on text the model never trained on. Second, compare with the counting model from Lesson 1, which is the *best possible* bigram model. Our network should land close to it.
'''),
code(r'''
with torch.no_grad():
    train_loss = F.cross_entropy(W[xs], ys).item()
    val_loss = F.cross_entropy(W[vx], vy).item()

# the counting model from Lesson 1, rebuilt in PyTorch
N = torch.zeros(vocab_size, vocab_size)
N.index_put_((xs, ys), torch.ones(len(xs)), accumulate=True)
P = (N + 1) / (N + 1).sum(1, keepdim=True)
count_val = -torch.log(P[vx, vy]).mean().item()

print(f"neural net  train {train_loss:.3f}   val {val_loss:.3f}")
print(f"counting model         val {count_val:.3f}")
'''),
md(r'''
Nearly identical. The network **learned the counting table by itself**, purely by following gradients. Nobody told it to count anything.

You can even check that the learned weights *are* the counts in disguise. After softmax, each row of `W` should look like the matching row of probabilities in `P`:
'''),
code(r'''
row = stoi["t"]
learned = F.softmax(W[row], dim=0).detach()
plt.figure(figsize=(10, 3))
plt.bar(range(vocab_size), P[row], alpha=0.6, label="counting")
plt.bar(range(vocab_size), learned, alpha=0.6, label="neural net")
plt.xticks(range(vocab_size), [c if c.strip() else "_" for c in chars], fontsize=7)
plt.title("Next-character probabilities after 't'")
plt.legend(); plt.show()
'''),
md(r'''
## 7. Sampling from the network

Generating works just like in Lesson 1: take the logits for the last character, turn them into probabilities, sample, append, repeat. `torch.multinomial` does the weighted random pick.
'''),
code(r'''
def generate(W, start="T", length=300):
    out = [stoi[start]]
    for _ in range(length):
        probs = F.softmax(W[out[-1]], dim=0)
        out.append(torch.multinomial(probs, 1).item())
    return "".join(itos[i] for i in out)

with torch.no_grad():
    print(generate(W))
'''),
md(r'''
Same quality as Lesson 1, as expected, because it's the same model. What changed is *how* we got it. We now have a learning machine: define a model with weights, define a loss, and gradient descent finds good weights for you.

## Recap

- **Tensors** are arrays that track gradients.
- A network outputs **logits**, and **softmax** turns them into probabilities.
- **Cross-entropy** loss measures how much probability the model gave the truth.
- **Gradient descent** repeats forward, backward, update until the loss stops falling.
- Always judge a model on **validation** data it never trained on.

**Next lesson:** before we make the network smarter, we fix the input. Real LLMs don't read single characters. They read *tokens* made by an algorithm called Byte Pair Encoding, and you'll build it from scratch.
'''),
]

HW = [
(r'''
### Task 1: Learning rate experiment
Train the bigram network three times, with learning rates `1`, `10` and `100`, for 200 steps each (same batch size). Store the final losses in a dictionary `final_losses = {1: ..., 10: ..., 100: ...}` and plot the three loss curves on one chart. Which one learns fastest? Is there a downside to going even higher?
''',
r'''
final_losses = {}   # YOUR CODE HERE
''',
r'''
def train(lr, steps=200):
    W = (torch.randn(vocab_size, vocab_size) * 0.01).requires_grad_(True)
    hist = []
    for _ in range(steps):
        ix = torch.randint(0, len(xs), (4096,))
        loss = F.cross_entropy(W[xs[ix]], ys[ix])
        W.grad = None; loss.backward()
        with torch.no_grad(): W -= lr * W.grad
        hist.append(loss.item())
    return hist

final_losses = {}
for lr in [1, 10, 100]:
    h = train(lr)
    final_losses[lr] = h[-1]
    plt.plot(h, label=f"lr={lr}")
plt.legend(); plt.xlabel("step"); plt.ylabel("loss"); plt.show()
print(final_losses)
# lr=100 learns fastest here. Push it much higher and the steps overshoot the valley,
# so the loss jumps around or even explodes.
''',
r'''check("Task 1: learning rates", lambda: set(final_losses) == {1, 10, 100} and final_losses[100] < final_losses[1])'''),

(r'''
### Task 2: Softmax and cross-entropy by hand
Write your own `my_softmax(logits)` and `my_cross_entropy(logits, targets)` using only basic tensor operations (`exp`, `sum`, `log`, indexing). They should match PyTorch's built-ins. Work on a batch: `logits` has shape `(B, V)` and `targets` has shape `(B,)`.

*Hint:* to avoid overflow, subtract each row's maximum before taking `exp`. It doesn't change the result. Can you see why?
''',
r'''
def my_softmax(logits):
    raise NotImplementedError   # YOUR CODE HERE

def my_cross_entropy(logits, targets):
    raise NotImplementedError   # YOUR CODE HERE
''',
r'''
def my_softmax(logits):
    z = logits - logits.max(dim=1, keepdim=True).values
    e = z.exp()
    return e / e.sum(dim=1, keepdim=True)

def my_cross_entropy(logits, targets):
    p = my_softmax(logits)
    return -p[torch.arange(len(targets)), targets].log().mean()

# Subtracting a constant c from every logit multiplies top and bottom of the softmax
# by exp(-c), which cancels out, so the probabilities are unchanged.
''',
r'''
def _t2():
    lg = torch.randn(8, vocab_size) * 5
    tg = torch.randint(0, vocab_size, (8,))
    return torch.allclose(my_softmax(lg), F.softmax(lg, dim=1), atol=1e-6) and \
           abs(my_cross_entropy(lg, tg).item() - F.cross_entropy(lg, tg).item()) < 1e-4
check("Task 2: softmax and cross-entropy by hand", _t2)
'''),

(r'''
### Task 3: Overfitting on purpose
Train a fresh bigram network on only the **first 2,000 characters** of the training data for 500 steps (use all 2,000 examples per step, learning rate 50). Store the training loss in `tiny_train` and the validation loss (on the full `vx, vy`) in `tiny_val`. Which is bigger, and what does the gap tell you?
''',
r'''
tiny_train, tiny_val = None, None   # YOUR CODE HERE
''',
r'''
tx, ty = xs[:2000], ys[:2000]
W2 = (torch.randn(vocab_size, vocab_size) * 0.01).requires_grad_(True)
for _ in range(500):
    loss = F.cross_entropy(W2[tx], ty)
    W2.grad = None; loss.backward()
    with torch.no_grad(): W2 -= 50 * W2.grad
with torch.no_grad():
    tiny_train = F.cross_entropy(W2[tx], ty).item()
    tiny_val = F.cross_entropy(W2[vx], vy).item()
print(f"train {tiny_train:.3f}   val {tiny_val:.3f}")
# Validation is clearly worse: with so little data the model memorises quirks of those
# 2,000 characters instead of general patterns. That gap is called overfitting.
''',
r'''check("Task 3: overfitting", lambda: tiny_train is not None and tiny_val > tiny_train + 0.2)'''),

(r'''
### Task 4 (challenge): Regularisation
Add a penalty to the loss that keeps weights small: `loss = cross_entropy + lam * (W**2).sum()`. Repeat Task 3 with `lam = 0.0002` and store the new validation loss in `reg_val`. Does it shrink the train/val gap? Then try `lam = 0.002`. What goes wrong when the penalty is too strong? Explain in a comment why pulling all logits towards 0 is similar to the "+1 smoothing" from Lesson 1.
''',
r'''
reg_val = None   # YOUR CODE HERE
''',
r'''
W3 = (torch.randn(vocab_size, vocab_size) * 0.01).requires_grad_(True)
for _ in range(500):
    loss = F.cross_entropy(W3[tx], ty) + 0.0002 * (W3 ** 2).sum()
    W3.grad = None; loss.backward()
    with torch.no_grad(): W3 -= 50 * W3.grad
with torch.no_grad():
    reg_val = F.cross_entropy(W3[vx], vy).item()
print(f"no penalty val {tiny_val:.3f}   with penalty val {reg_val:.3f}")
# With lam = 0.002 both train and val get worse: the penalty is so strong the model can no
# longer fit even the training data (underfitting).
# Logits of 0 everywhere mean a uniform distribution. Pulling weights towards 0 pulls every
# row towards uniform, just like adding 1 to every count spreads probability over rare pairs.
''',
r'''check("Task 4: regularisation", lambda: reg_val is not None and reg_val < tiny_val)'''),
]
