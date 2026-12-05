import importlib, sys, os
from nb import md, code, save, CHECK

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "llm-from-scratch-beginner")
import os
LESSONS = os.environ.get("ONLY", "l1 l2 l3 l4 l5 l6").split()
NAMES = {
    "l1": "01_what_is_a_language_model",
    "l2": "02_from_counting_to_learning",
    "l3": "03_tokenization_bpe",
    "l4": "04_embeddings_and_context",
    "l5": "05_self_attention",
    "l6": "06_mini_gpt",
}

HW_INTRO = md(r'''
---
# Homework

Time to make it stick. Each task has a code cell for your answer and a **check cell** right after it. Run the check to see if you're done:

- `PASS` means your answer works
- `NOT YET` means something is off (the message gives a hint)
- `TODO` means you haven't started yet

Tasks marked **(challenge)** are harder and optional. Stuck? The solutions notebook for this lesson is in the `solutions` folder, but give each task a real try first. The struggle is where the learning happens.
''')

for key in LESSONS:
    L = importlib.import_module(key)
    cells = list(L.MAIN) + [HW_INTRO, code(CHECK)]
    if hasattr(L, "HELPER"):
        cells.append(L.HELPER)
    for task_md, stub, sol, chk in L.HW:
        cells += [md(task_md), code(stub), code(chk)]
    cells.append(md("---\n**Done?** Great work. On to the next lesson!" if key != "l6"
                    else "---\n**You finished the course.** You built a GPT from scratch. Be proud of that."))
    save(cells, f"{ROOT}/lessons/{NAMES[key]}.ipynb")

    scells = [md(f"# Solutions: {L.TITLE}\n\nWorked solutions for the homework. Run the setup cell first: it rebuilds everything from the lesson that the tasks need.\n\nTry each task yourself before reading the answer.")]
    scells += list(L.SETUP) + [code(CHECK)]
    if hasattr(L, "HELPER"):
        scells.append(L.HELPER)
    for task_md, stub, sol, chk in L.HW:
        scells += [md(task_md), code(sol), code(chk)]
    save(scells, f"{ROOT}/solutions/{NAMES[key]}_solutions.ipynb")
    print("built", key)
