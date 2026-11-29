# Loads the Connect4 class straight out of Connect_4.ipynb
# so the tests and experiments always use the real game code

import json
import os

NB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Connect_4.ipynb")


def load_engine():
    with open(NB_PATH, encoding="utf-8") as f:
        nb = json.load(f)
    ns = {}
    for cell in nb["cells"]:
        src = "".join(cell["source"])
        # Only grab the constants and the Connect4 class, skip the input loops
        if cell["cell_type"] == "code" and ("ROW, COL" in src or "class Connect4" in src):
            exec(src, ns)
    return ns
