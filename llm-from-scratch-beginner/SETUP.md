# Setup guide

You need Python plus four libraries: PyTorch, NumPy, Matplotlib and Jupyter. Pick **one** option below.

---

## Option A: Windows, Mac or Linux with plain Python (recommended)

**1. Install Python 3.10 or newer** from [python.org](https://www.python.org/downloads/). On Windows, tick **"Add python.exe to PATH"** in the installer.

**2. Open a terminal** (Windows: PowerShell; Mac: Terminal) and go to the course folder:

```powershell
cd path\to\llm-from-scratch-beginner
```

**3. Create a virtual environment** (a private box for this course's libraries) and activate it:

Windows (PowerShell):
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
If PowerShell says scripts are disabled, run this once and try again:
```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Mac / Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**4. Install the libraries:**
```powershell
pip install torch numpy matplotlib jupyterlab
```
This downloads PyTorch, which is a big package (a few hundred MB), so give it a few minutes.

**5. Start Jupyter:**
```powershell
jupyter lab
```
Your browser opens. Go into the `lessons` folder and open `01_what_is_a_language_model.ipynb`.

Next time, you only need step 2, the activate line from step 3, and step 5.

---

## Option B: Anaconda / Miniconda

```powershell
conda create -n llm-course python=3.11 -y
conda activate llm-course
pip install torch numpy matplotlib jupyterlab
jupyter lab
```

---

## Option C: VS Code

Do steps 1 to 4 of Option A, then install the **Python** and **Jupyter** extensions in VS Code. Open the course folder, open a notebook, and pick the `.venv` interpreter in the top-right kernel picker.

---

## Option D: Google Colab (nothing to install)

1. Go to [colab.research.google.com](https://colab.research.google.com) and upload a lesson notebook (File > Upload notebook).
2. Click the folder icon on the left and upload `data/shakespeare.txt`.
3. In the first code cell, change `"../data/shakespeare.txt"` to `"shakespeare.txt"`.

PyTorch, NumPy and Matplotlib are already installed on Colab.

---

## Check that everything works

Run this in a notebook cell:

```python
import torch, numpy, matplotlib
print("PyTorch", torch.__version__, "| GPU available:", torch.cuda.is_available())
```

If it prints a version number, you're ready. "GPU available: False" is completely fine for this course.

## Troubleshooting

- **`FileNotFoundError: ../data/shakespeare.txt`**: open the notebooks from inside the `lessons` (or `solutions`) folder, so the `data` folder is one level up. Don't move the notebooks out of the course folder.
- **`ModuleNotFoundError: No module named 'torch'`**: the notebook is using a different Python than the one you installed into. In Jupyter, start it from the activated environment (step 3). In VS Code, pick the `.venv` kernel.
- **Training feels slow**: close other heavy programs. Lesson 6 takes a few minutes on a CPU, which is normal.
