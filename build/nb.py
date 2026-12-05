import nbformat as nbf


def md(s):
    return nbf.v4.new_markdown_cell(s.strip("\n"))


def code(s):
    return nbf.v4.new_code_cell(s.strip("\n"))


def save(cells, path):
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    }
    nbf.write(nb, path)


CHECK = r'''
def check(name, fn):
    """Runs a small test for a homework task. Prints PASS or tells you what is missing."""
    try:
        ok = fn()
        print(("PASS   " if ok else "NOT YET") + "  " + name)
    except NotImplementedError:
        print("TODO     " + name + "  (not started)")
    except Exception as e:
        print("NOT YET  " + name + "  -> " + type(e).__name__ + ": " + str(e)[:120])
'''
