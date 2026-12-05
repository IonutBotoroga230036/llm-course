from nb import md, code

TITLE = "Lesson 3: Tokenization with Byte Pair Encoding"

SETUP = [code(r'''
from collections import Counter
import matplotlib.pyplot as plt

text = open("../data/shakespeare.txt", encoding="utf-8").read()
sample = text[:50_000]

def get_stats(ids):
    return Counter(zip(ids, ids[1:]))

def merge(ids, pair, new_id):
    out, i = [], 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id); i += 2
        else:
            out.append(ids[i]); i += 1
    return out

def train_bpe(text, num_merges):
    ids = list(text.encode("utf-8"))
    merges, vocab = {}, {i: bytes([i]) for i in range(256)}
    for k in range(num_merges):
        stats = get_stats(ids)
        if not stats:
            break
        pair = max(stats, key=stats.get)
        new_id = 256 + k
        ids = merge(ids, pair, new_id)
        merges[pair] = new_id
        vocab[new_id] = vocab[pair[0]] + vocab[pair[1]]
    return merges, vocab

def encode(text, merges):
    ids = list(text.encode("utf-8"))
    while len(ids) >= 2:
        stats = get_stats(ids)
        pair = min(stats, key=lambda p: merges.get(p, float("inf")))
        if pair not in merges:
            break
        ids = merge(ids, pair, merges[pair])
    return ids

def decode(ids, vocab):
    return b"".join(vocab[i] for i in ids).decode("utf-8", errors="replace")

merges, vocab = train_bpe(sample, 200)
''')]

MAIN = [
md(r'''
# Lesson 3: Tokenization with Byte Pair Encoding

So far our models read text one **character** at a time. That works, but it's wasteful. The word `the` costs three predictions, even though it's one of the most predictable things in English. Real LLMs read **tokens**: frequent chunks like `the`, `ing` or ` king`.

GPT, Llama, Claude and almost every modern LLM build their tokens with an algorithm called **Byte Pair Encoding (BPE)**. It's surprisingly simple, and in this lesson you'll write it from scratch.

**What you will learn**
1. Why character-level and word-level tokens are both bad ideas
2. How text becomes bytes (UTF-8)
3. The BPE training algorithm: merge the most common pair, repeat
4. How to encode and decode with your own tokenizer
5. Why LLMs are weirdly bad at spelling and counting letters

**Time:** about 50 minutes, plus homework.
'''),
md(r'''
## 1. The Goldilocks problem

There are two obvious ways to tokenize, and both are bad:

- **Characters**: a tiny vocabulary (65 symbols) and nothing is ever unknown, but sequences are long. The model wastes its limited context and compute on predictable letters.
- **Whole words**: short sequences, but the vocabulary explodes (hundreds of thousands of words), and any word the model never saw, like a typo, a name or a new slang word, simply can't be represented.

BPE sits in between. It starts from single bytes and **learns** which chunks are common enough to deserve their own token. Common words become one token, rare words get split into pieces, and nothing is ever unknown.

## 2. Text is bytes

Computers store text as **bytes** (numbers from 0 to 255) using an encoding called UTF-8. English letters take one byte each, while emoji and many non-English letters take several. Starting BPE from bytes means our tokenizer can handle *any* text in any language.
'''),
code(r'''
from collections import Counter
import matplotlib.pyplot as plt

for s in ["hello", "café", "Ionuț", "🤖"]:
    b = list(s.encode("utf-8"))
    print(f"{s!r:10} -> {len(s)} characters, {len(b)} bytes: {b}")
'''),
md(r'''
## 3. The BPE algorithm

Training BPE takes three steps:

1. Turn the training text into a list of byte IDs (0 to 255).
2. Find the **most frequent adjacent pair** of IDs.
3. Replace every occurrence of that pair with a **new ID** (256, 257, ...) and remember the merge.

Repeat step 2 and 3 as many times as you want. Every merge adds one token to the vocabulary and makes the sequence shorter.

Let's train on the first 50,000 characters of Shakespeare. First, the two helpers.
'''),
code(r'''
text = open("../data/shakespeare.txt", encoding="utf-8").read()
sample = text[:50_000]

def get_stats(ids):
    """Count how often each adjacent pair appears."""
    return Counter(zip(ids, ids[1:]))

def merge(ids, pair, new_id):
    """Replace every occurrence of `pair` in `ids` with `new_id`."""
    out, i = [], 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id); i += 2
        else:
            out.append(ids[i]); i += 1
    return out

ids = list(sample.encode("utf-8"))
stats = get_stats(ids)
print("Most common pairs:")
for (a, b), c in stats.most_common(5):
    print(f"  {bytes([a, b])!r:8} appears {c} times")

print(merge([1, 2, 3, 1, 2], (1, 2), 99))   # -> [99, 3, 99]
'''),
md(r'''
Now the training loop. We also keep a `vocab` dictionary that maps each token ID back to the bytes it stands for, so we can decode later. Watch the merges print out. You can see the tokenizer *discovering* English, starting with letter pairs and then building up to whole words.
'''),
code(r'''
def train_bpe(text, num_merges, verbose=False):
    ids = list(text.encode("utf-8"))
    merges = {}                                 # (id_a, id_b) -> new_id
    vocab = {i: bytes([i]) for i in range(256)}
    for k in range(num_merges):
        stats = get_stats(ids)
        if not stats:
            break
        pair = max(stats, key=stats.get)
        new_id = 256 + k
        ids = merge(ids, pair, new_id)
        merges[pair] = new_id
        vocab[new_id] = vocab[pair[0]] + vocab[pair[1]]
        if verbose and (k < 15 or k % 25 == 0):
            print(f"merge {k:3d}: {vocab[pair[0]]!r} + {vocab[pair[1]]!r} -> {vocab[new_id]!r}")
    return merges, vocab

merges, vocab = train_bpe(sample, 200, verbose=True)
'''),
md(r'''
Look at the first merges: `e` + space, `t` + `h`, then later space + `th`. The algorithm has no idea what English is. It just keeps gluing together whatever appears most often, and meaningful pieces fall out.

## 4. Encoding and decoding

**Decoding** is easy: look up the bytes for each ID and join them.

**Encoding** new text is slightly trickier. We start from bytes and apply merges **in the same order they were learned**. Merges learned early are the most common ones, and later merges depend on them (you can't make `the` before you have `th`). So at each step we find the pair whose merge was learned earliest and apply it, until no learned merges are left.
'''),
code(r'''
def decode(ids, vocab):
    return b"".join(vocab[i] for i in ids).decode("utf-8", errors="replace")

def encode(text, merges):
    ids = list(text.encode("utf-8"))
    while len(ids) >= 2:
        stats = get_stats(ids)
        # the pair that was merged earliest during training (lowest new_id)
        pair = min(stats, key=lambda p: merges.get(p, float("inf")))
        if pair not in merges:
            break          # nothing left to merge
        ids = merge(ids, pair, merges[pair])
    return ids

s = "To be, or not to be, that is the question."
toks = encode(s, merges)
print(len(s), "characters ->", len(toks), "tokens")
print([decode([t], vocab) for t in toks])
print("round trip ok:", decode(toks, vocab) == s)
'''),
md(r'''
Common words like ` the` or ` to` are now single tokens, while rarer ones are split into pieces. And the round trip is lossless: decoding gives back exactly the original text.

## 5. Seeing tokens

Here's a little helper that colours each token so you can see the boundaries. This is the same view you get on OpenAI's online tokenizer page.
'''),
code(r'''
from IPython.display import HTML, display

def show_tokens(text, merges, vocab):
    colours = ["#fde68a", "#bfdbfe", "#bbf7d0", "#fecaca", "#ddd6fe"]
    parts = []
    for i, t in enumerate(encode(text, merges)):
        piece = decode([t], vocab).replace(" ", "&nbsp;").replace("\n", "\\n")
        parts.append(f'<span style="background:{colours[i % 5]};color:#111;padding:1px 2px;margin:1px;border-radius:3px;font-family:monospace">{piece}</span>')
    display(HTML("".join(parts)))

show_tokens("ROMEO: But soft, what light through yonder window breaks?", merges, vocab)
show_tokens("The transformer architecture revolutionised machine learning.", merges, vocab)
'''),
md(r'''
Notice the difference. Shakespeare-style words compress nicely, because that's what the tokenizer trained on. Modern technical words like "transformer" shatter into many small pieces. **A tokenizer is only as good as the text it was trained on.** That's why tokenizers for GPT models are trained on huge, diverse datasets.

## 6. Why LLMs struggle with spelling

Here's a famous puzzle: why do chatbots sometimes miscount the letters in "strawberry"?

Because they never see letters. They see token IDs. If `berry` is a single token, the model has to *remember* that token 4321 contains two r's. It can't look inside. Tokenization explains a whole family of strange LLM behaviours: trouble with spelling, reversing words, arithmetic on long numbers, and rhyming.
'''),
code(r'''
for w in ["strawberry", " king", " the", "12345678"]:
    toks = encode(w, merges)
    print(f"{w!r:13} -> {[decode([t], vocab) for t in toks]}")
'''),
md(r'''
## 7. The trade-off: vocabulary size vs. sequence length

More merges means a bigger vocabulary and shorter sequences. Let's measure the **compression ratio** (bytes per token) as we add merges. Since we kept the merges in order, we can measure every vocabulary size from one training run by applying only the first *k* merges.
'''),
code(r'''
big_merges, big_vocab = train_bpe(sample, 400)
test = text[100_000:110_000]       # text the tokenizer did not train on
n_bytes = len(test.encode("utf-8"))

sizes, ratios = [], []
for k in [0, 25, 50, 100, 200, 300, 400]:
    m = {p: i for p, i in big_merges.items() if i < 256 + k}
    sizes.append(256 + k)
    ratios.append(n_bytes / len(encode(test, m)))

plt.plot(sizes, ratios, marker="o")
plt.xlabel("vocabulary size"); plt.ylabel("bytes per token")
plt.title("Bigger vocabulary = shorter sequences")
plt.show()
'''),
md(r'''
Gains are big at first, then shrink. Each new merge helps less, because the most common pairs are already used up. Real models pick a vocabulary of about 32,000 to 200,000 tokens, a balance between short sequences and a manageable embedding table (you'll meet embedding tables in Lesson 4).

## Recap

- LLMs read **tokens**, not characters or words.
- **BPE** starts from bytes and repeatedly merges the most frequent pair.
- Encoding applies merges in the order they were learned, and decoding just concatenates bytes.
- Tokenization explains many quirks, like bad spelling and letter counting.
- Vocabulary size trades sequence length against model size.

**For the rest of the course** we go back to character tokens, to keep models small and training fast on a laptop. Everything you build works the same way with BPE tokens. Swapping in your tokenizer is one of the Lesson 6 homework tasks.

**Next lesson:** a neural network that looks at *several* previous tokens at once, using embeddings.
'''),
]

HW = [
(r'''
### Task 1: Your first tokenizer stats
Using the `merges` and `vocab` from the lesson (200 merges), find the **longest token** in the vocabulary (most bytes). Store its decoded text in `longest_token`. Then count how many tokens `encode` produces for the sentence `"O Romeo, Romeo, wherefore art thou Romeo?"` and store it in `romeo_tokens`.
''',
r'''
longest_token = None   # YOUR CODE HERE
romeo_tokens = None    # YOUR CODE HERE
''',
r'''
longest_id = max(vocab, key=lambda i: len(vocab[i]))
longest_token = vocab[longest_id].decode("utf-8", errors="replace")
romeo_tokens = len(encode("O Romeo, Romeo, wherefore art thou Romeo?", merges))
print(repr(longest_token), romeo_tokens)
''',
r'''check("Task 1: tokenizer stats", lambda: isinstance(longest_token, str) and len(longest_token) >= 4 and 10 < romeo_tokens < 42)'''),

(r'''
### Task 2: Round-trip test
A tokenizer must never lose information. Write `roundtrip_ok(texts, merges, vocab)` that returns `True` only if `decode(encode(t))` gives back every text exactly. Test it on Shakespeare, on a sentence with accents and emoji, and on an empty string.
''',
r'''
def roundtrip_ok(texts, merges, vocab):
    raise NotImplementedError   # YOUR CODE HERE
''',
r'''
def roundtrip_ok(texts, merges, vocab):
    return all(decode(encode(t, merges), vocab) == t for t in texts)

tests = [text[5000:6000], "Café crème, Ionuț, naïve 🤖!", ""]
print(roundtrip_ok(tests, merges, vocab))
''',
r'''check("Task 2: round trip", lambda: roundtrip_ok(["Café 🤖", "", "To be or not"], merges, vocab) is True)'''),

(r'''
### Task 3: Train on different text
Write two or three paragraphs of your own text (an email, a story, notes, anything modern) and store it in `my_text`. Compare the bytes-per-token ratio on `my_text` for (a) the Shakespeare tokenizer and (b) a new tokenizer with 200 merges trained on Shakespeare **plus** `my_text`. Store the ratios in `ratio_shakespeare` and `ratio_mixed`. What happens, and why?
''',
r'''
my_text = ""                 # YOUR TEXT HERE
ratio_shakespeare = None     # YOUR CODE HERE
ratio_mixed = None           # YOUR CODE HERE
''',
r'''
my_text = ("Hi team, quick update on the machine learning project. The training pipeline is "
           "finally running on the new GPU server, and the validation accuracy improved after we "
           "fixed the data loader. Next week I will benchmark the transformer model against the "
           "baseline and share the results in the project dashboard. ") * 3
ratio = lambda t, m: len(t.encode("utf-8")) / len(encode(t, m))
ratio_shakespeare = ratio(my_text, merges)
mixed_merges, _ = train_bpe(sample + my_text * 5, 200)
ratio_mixed = ratio(my_text, mixed_merges)
print(f"Shakespeare tokenizer: {ratio_shakespeare:.2f} bytes/token")
print(f"Mixed tokenizer:       {ratio_mixed:.2f} bytes/token")
# The mixed tokenizer compresses modern text better because it learned merges for words
# like "training" and "model". A tokenizer favours whatever text it was trained on.
''',
r'''check("Task 3: train on your own text", lambda: len(my_text) > 100 and ratio_mixed > ratio_shakespeare)'''),

(r'''
### Task 4 (challenge): Special tokens
Chat models use **special tokens** like `<|endoftext|>` that must always be a single token and never get split. Write `encode_with_special(text, merges, special)` where `special` is a dict like `{"<|endoftext|>": 1000}`. Split the text on the special strings, encode the normal parts with `encode`, and insert the special ID in between. Also extend decoding so it works with the special ID (store your decode function as `decode_with_special(ids, vocab, special)`).
''',
r'''
def encode_with_special(text, merges, special):
    raise NotImplementedError   # YOUR CODE HERE

def decode_with_special(ids, vocab, special):
    raise NotImplementedError   # YOUR CODE HERE
''',
r'''
import re

def encode_with_special(text, merges, special):
    pattern = "(" + "|".join(re.escape(s) for s in special) + ")"
    out = []
    for part in re.split(pattern, text):
        if part in special:
            out.append(special[part])
        elif part:
            out.extend(encode(part, merges))
    return out

def decode_with_special(ids, vocab, special):
    inv = {i: s.encode("utf-8") for s, i in special.items()}
    return b"".join(inv.get(i, vocab.get(i, b"")) for i in ids).decode("utf-8", errors="replace")

sp = {"<|endoftext|>": 1000}
t = "the end<|endoftext|>a new story"
e = encode_with_special(t, merges, sp)
print(e)
print(decode_with_special(e, vocab, sp))
''',
r'''
def _t4():
    sp = {"<|endoftext|>": 1000}
    t = "the end<|endoftext|>new"
    e = encode_with_special(t, merges, sp)
    return e.count(1000) == 1 and decode_with_special(e, vocab, sp) == t
check("Task 4: special tokens", _t4)
'''),
]
