# LLM from Scratch: Zero to Mini-GPT

A hands-on beginner course. In six notebooks you go from "what is a language model?" to training your own small GPT on Shakespeare, writing every line yourself.

No PhD required. If you know basic Python (variables, loops, functions, lists), you can do this course.

## What you will build

| # | Lesson | You build | Time |
|---|---|---|---|
| 1 | What is a language model? *(free preview)* | A counting-based text generator, and the loss every LLM is trained on | ~45 min |
| 2 | From counting to learning | Your first neural network and a gradient descent training loop | ~60 min |
| 3 | Tokenization with BPE | The Byte Pair Encoding tokenizer used by GPT and Llama | ~50 min |
| 4 | Seeing more context with embeddings | A neural language model with learned embeddings | ~60 min |
| 5 | Self-attention from scratch | The attention mechanism at the heart of the transformer | ~75 min |
| 6 | Build and train your own mini-GPT | A full transformer that writes Shakespeare-style text | ~90 min |

Every lesson ends with **four homework tasks** (one challenge task) with **automatic checks**, so you know right away when you got it right. Worked solutions are in the `solutions` folder.

## Folder structure

```
llm-from-scratch-beginner/
  README.md          <- you are here
  SETUP.md           <- install guide (Windows, Mac, Linux, Google Colab)
  data/
    shakespeare.txt  <- training text (public domain)
  lessons/           <- the six lesson notebooks, work through them in order
  solutions/         <- worked homework solutions for each lesson
```

## How to take the course

1. Follow `SETUP.md` to install Python and the libraries (about 10 minutes).
2. Open `lessons/01_what_is_a_language_model.ipynb` and run the cells from top to bottom. Read the text, run the code, and change things to see what happens.
3. Do the homework at the end of each lesson. Run each check cell until it says `PASS`.
4. Only open the solutions after a real attempt.

## Requirements

- Python 3.10 or newer
- PyTorch, NumPy, Matplotlib, Jupyter
- Any laptop from the last few years. No GPU needed: every lesson trains in minutes on a normal CPU.

## Licence

The course notebooks are for your personal learning. Please don't share or resell them. The Shakespeare text is in the public domain.
