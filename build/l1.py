from nb import md, code

TITLE = "Lesson 1: What is a language model?"

SETUP = [code(r'''
import numpy as np
import matplotlib.pyplot as plt

text = open("../data/shakespeare.txt", encoding="utf-8").read()
chars = sorted(set(text))
vocab_size = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for ch, i in stoi.items()}
encode = lambda s: [stoi[c] for c in s]
decode = lambda ids: "".join(itos[i] for i in ids)

N = np.zeros((vocab_size, vocab_size), dtype=np.int64)
ids = encode(text)
for a, b in zip(ids, ids[1:]):
    N[a, b] += 1
P = (N + 1) / (N + 1).sum(axis=1, keepdims=True)
rng = np.random.default_rng(42)

def nll(P, ids):
    return float(np.mean([-np.log(P[a, b]) for a, b in zip(ids, ids[1:])]))
''')]

MAIN = [
md(r'''
# Lesson 1: What is a language model?

**Free preview lesson** of *LLM from Scratch: Zero to Mini-GPT*.

ChatGPT, Claude and Gemini look like magic, but at their core they all do one simple thing:

> **Given some text, predict what comes next.**

That's it. A *language model* is a machine that assigns a probability to every possible next piece of text. Write a good enough one, sample from it over and over, and it starts to write.

In this lesson you will build your first language model in about 40 lines of Python, with **no neural networks at all**. By the end of the course you will have built a small GPT that writes Shakespeare-style text, and you will understand every line of it.

**What you will learn**
1. How text becomes numbers (tokens)
2. How counting can predict the next character
3. How to *sample* new text from a model
4. How to *score* a model with a single number (the loss)

**Time:** about 45 minutes, plus homework.
'''),
md(r'''
## 1. Our training data

Every language model learns from text. We'll use about 1 MB of Shakespeare's plays (public domain). It's small enough to train on a laptop, and its style is so recognisable that you can *see* when your model starts learning.
'''),
code(r'''
import numpy as np
import matplotlib.pyplot as plt

text = open("../data/shakespeare.txt", encoding="utf-8").read()
print("Number of characters:", len(text))
print("-" * 40)
print(text[:500])
'''),
md(r'''
## 2. From text to numbers

Computers can't do maths on letters, so step one is always the same: give every symbol an ID number. Each symbol is a **token**. In this lesson a token is a single character. (In Lesson 3 you'll build the smarter tokenizer that real LLMs use.)

The set of all tokens is the **vocabulary**.
'''),
code(r'''
chars = sorted(set(text))
vocab_size = len(chars)
print("Vocabulary size:", vocab_size)
print("".join(chars))
'''),
md(r'''
Now two little lookup tables: `stoi` (string to integer) and `itos` (integer to string). With them we can **encode** text into a list of numbers and **decode** it back.
'''),
code(r'''
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for ch, i in stoi.items()}

encode = lambda s: [stoi[c] for c in s]
decode = lambda ids: "".join(itos[i] for i in ids)

example = encode("To be, or not to be")
print(example)
print(decode(example))
'''),
md(r'''
That round trip (text, numbers, text) is exactly what happens every time you send a message to an LLM.

## 3. The simplest possible model: counting pairs

Here's our first prediction strategy. To guess the character after `t`, look at every `t` in Shakespeare and count what came next. If `h` followed `t` most often, `h` is our best guess.

A model that looks at **one** previous token to predict the next is called a **bigram model** ("bi" = two tokens: the current one and the next).

We store the counts in a table `N`, where `N[a, b]` = how often character `b` came right after character `a`.
'''),
code(r'''
N = np.zeros((vocab_size, vocab_size), dtype=np.int64)
ids = encode(text)
for a, b in zip(ids, ids[1:]):
    N[a, b] += 1

print("How often 'h' follows 't':", N[stoi["t"], stoi["h"]])
print("How often 'x' follows 't':", N[stoi["t"], stoi["x"]])
'''),
md(r'''
Let's *look* at the table. Each row is a "current character", each column a "next character", and brighter means more common. To keep it readable we only show lowercase letters and the space.
'''),
code(r'''
show = list(" abcdefghijklmnopqrstuvwxyz")
idx = [stoi[c] for c in show]
sub = N[np.ix_(idx, idx)]

plt.figure(figsize=(8, 7))
plt.imshow(np.log1p(sub), cmap="viridis")
labels = ["_" if c == " " else c for c in show]
plt.xticks(range(len(show)), labels)
plt.yticks(range(len(show)), labels)
plt.xlabel("next character")
plt.ylabel("current character")
plt.title("Bigram counts (log scale, _ = space)")
plt.colorbar(label="log(1 + count)")
plt.show()
'''),
md(r'''
Spend a minute with this picture. You can spot real English patterns:
- the bright `q` to `u` cell (q is almost always followed by u)
- after `_` (space), many letters are bright, since words can start with almost anything
- vowels and consonants tend to alternate

The model hasn't been told *any* rules of English. It found them by counting.

## 4. From counts to probabilities

Counts become **probabilities** when we divide each row by its total, so every row sums to 1. Row `t` then reads as: "after a `t`, the chance of each next character is ...".

One catch: if a pair never appeared, its probability would be exactly 0, and later we'd divide by zero or take `log(0)`. The standard fix is to add 1 to every count first (called **smoothing**), so nothing is ever impossible, just very unlikely.
'''),
code(r'''
P = (N + 1) / (N + 1).sum(axis=1, keepdims=True)

row = P[stoi["t"]]
top = np.argsort(row)[::-1][:5]
print("After 't', the most likely next characters are:")
for i in top:
    print(f"  {itos[i]!r}: {row[i]:.1%}")
'''),
md(r'''
## 5. Generating text: sampling

Now the fun part. To write new text:
1. Start with a character.
2. Look up its row of probabilities.
3. Pick the next character *randomly*, weighted by those probabilities.
4. Repeat with the character you just picked.

Why randomly instead of always picking the most likely one? Try it in the homework: always picking the top choice gets stuck in loops like `the the the`. Randomness is what makes models creative. This loop (predict, sample, append, repeat) is *exactly* how ChatGPT writes its answers, one token at a time.
'''),
code(r'''
rng = np.random.default_rng(42)

def generate(P, start="T", length=300):
    out = [stoi[start]]
    for _ in range(length):
        probs = P[out[-1]]
        nxt = rng.choice(vocab_size, p=probs)
        out.append(nxt)
    return decode(out)

print(generate(P))
'''),
md(r'''
It's gibberish, but *structured* gibberish. It has word-like chunks, line breaks, capital letters after newlines and character names with colons. Not bad for a lookup table!

The problem is obvious, though: the model only ever sees **one** character back. It has no idea what word it's in, let alone what sentence. Every lesson from here on is about letting the model see more context and use it more cleverly.

## 6. Scoring a model: the loss

"It looks better" isn't science. We need **one number** that says how good a model is, so we can compare models and improve them.

The idea: a good model should give **high probability to the text that actually happened**. For each real next character, we look up the probability the model gave it. We take the log (to turn tiny products into manageable sums), flip the sign (so smaller = better) and average:

$$\text{loss} = -\frac{1}{n}\sum_{i=1}^{n} \log P(\text{actual next char}_i \mid \text{previous char}_i)$$

This is called the **negative log-likelihood** or **cross-entropy loss**. It's the *same* number every LLM, including GPT-4 and Claude, is trained to make smaller.

Two reference points:
- A model that guesses uniformly at random scores $\log(65) \approx 4.17$.
- A perfect model that is always 100% sure and always right scores $0$.
'''),
code(r'''
def nll(P, ids):
    total = 0.0
    for a, b in zip(ids, ids[1:]):
        total += -np.log(P[a, b])
    return total / (len(ids) - 1)

print("Random guessing loss:", round(np.log(vocab_size), 3))
print("Bigram model loss:   ", round(nll(P, ids[:200_000]), 3))
'''),
md(r'''
Our counting model takes the loss from about **4.17** down to about **2.5**. That's real learning. Remember that number, because in Lesson 6 your mini-GPT will beat it by a wide margin.

## Recap

- A **language model** predicts the next token given the previous ones.
- Text becomes numbers through a **tokenizer** (`encode` / `decode`).
- A **bigram** model predicts from one previous token, and you can build it just by counting.
- New text is made by **sampling** one token at a time.
- Models are scored with **cross-entropy loss**, where lower is better.

**Next lesson:** we'll replace the counting table with a tiny neural network that *learns* the same table by gradient descent. That's the exact mechanism that trains every modern LLM.
'''),
]

# (task markdown, stub code, solution code, check code)
HW = [
(r'''
### Task 1: What follows `q`?
Using the count table `N`, find the character that most often follows `q` and the percentage of the time it does. Store the character in `after_q` and the share (a number between 0 and 1) in `share_q`.
''',
r'''
after_q = None   # YOUR CODE HERE
share_q = None   # YOUR CODE HERE
''',
r'''
row = N[stoi["q"]]
after_q = itos[int(row.argmax())]
share_q = row.max() / row.sum()
print(after_q, f"{share_q:.1%}")
''',
r'''check("Task 1: what follows q", lambda: after_q == "u" and 0.9 < share_q <= 1.0)'''),

(r'''
### Task 2: Greedy decoding
Write `generate_greedy(P, start, length)` that always picks the **most likely** next character instead of sampling. Generate 100 characters starting from `"T"` and look at the result. In one sentence (as a comment), explain why it gets stuck.
''',
r'''
def generate_greedy(P, start="T", length=100):
    raise NotImplementedError   # YOUR CODE HERE

# print(generate_greedy(P))
# Why does it get stuck?  ...
''',
r'''
def generate_greedy(P, start="T", length=100):
    out = [stoi[start]]
    for _ in range(length):
        out.append(int(P[out[-1]].argmax()))
    return decode(out)

print(generate_greedy(P))
# It gets stuck because the model only sees one character, so once it reaches a
# character whose top choice leads back to a character it has visited, it loops forever.
''',
r'''check("Task 2: greedy decoding", lambda: generate_greedy(P, "T", 50) == generate_greedy(P, "T", 50) and len(generate_greedy(P, "T", 50)) == 51)'''),

(r'''
### Task 3: Temperature
Real chatbots have a **temperature** setting. You divide the log-probabilities by a temperature `T`, then turn them back into probabilities:

$$p_i^{(T)} = \frac{\exp(\log p_i / T)}{\sum_j \exp(\log p_j / T)}$$

Write `apply_temperature(probs, T)` that returns the new probability vector. Then generate text with `T = 0.5` and `T = 2.0` and compare. Which one is "safer", and which one is "wilder"?
''',
r'''
def apply_temperature(probs, T):
    raise NotImplementedError   # YOUR CODE HERE
''',
r'''
def apply_temperature(probs, T):
    logits = np.log(probs) / T
    logits -= logits.max()          # numerical stability
    e = np.exp(logits)
    return e / e.sum()

def generate_t(P, T, start="T", length=200):
    out = [stoi[start]]
    for _ in range(length):
        out.append(rng.choice(vocab_size, p=apply_temperature(P[out[-1]], T)))
    return decode(out)

print("T = 0.5 (safer):\n", generate_t(P, 0.5))
print("\nT = 2.0 (wilder):\n", generate_t(P, 2.0))
''',
r'''
def _t3():
    p = np.array([0.7, 0.2, 0.1])
    lo, hi = apply_temperature(p, 0.5), apply_temperature(p, 2.0)
    return abs(lo.sum() - 1) < 1e-6 and lo[0] > 0.7 > hi[0] and np.allclose(apply_temperature(p, 1.0), p)
check("Task 3: temperature", _t3)
'''),

(r'''
### Task 4 (challenge): A trigram model
Build a **trigram** model that looks at the previous **two** characters. Use a 3D count table `N3[a, b, c]` with add-1 smoothing, write its loss function, and compare it with the bigram loss on the same text slice `ids[:200_000]`. Store the trigram loss in `trigram_loss`.

*Hint:* `N3 = np.zeros((vocab_size,) * 3)`, and loop over `zip(ids, ids[1:], ids[2:])`.

Bonus question to think about: why can't we just keep going to 10-grams, 20-grams and so on? (Count how many cells the table would need.)
''',
r'''
trigram_loss = None   # YOUR CODE HERE
''',
r'''
N3 = np.zeros((vocab_size,) * 3, dtype=np.int64)
for a, b, c in zip(ids, ids[1:], ids[2:]):
    N3[a, b, c] += 1
P3 = (N3 + 1) / (N3 + 1).sum(axis=2, keepdims=True)

sl = ids[:200_000]
trigram_loss = np.mean([-np.log(P3[a, b, c]) for a, b, c in zip(sl, sl[1:], sl[2:])])
print("bigram loss :", round(nll(P, sl), 3))
print("trigram loss:", round(trigram_loss, 3))
# A 10-gram table would need 65**10, about 1.3e18 cells: more than all the memory on Earth,
# and almost every cell would be empty. That is why we need neural networks.
''',
r'''check("Task 4: trigram model", lambda: trigram_loss is not None and 1.5 < trigram_loss < nll(P, ids[:200_000]))'''),
]
