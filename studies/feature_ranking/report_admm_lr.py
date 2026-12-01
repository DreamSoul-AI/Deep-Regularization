"""Plot the final 32 ADMM support decisions for each learning-rate schedule."""

import argparse
import json
from pathlib import Path

import torch  # Load the Windows training runtime before the plotting backend.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch


def plot(source, output):
    raw = json.loads(source.read_text(encoding="utf-8"))
    run, = (row for row in raw["runs"] if (row["task"],row["seed"])==("xor",4))
    labels = {
        "original_cosine":"Cosine to 0.00003",
        "higher_floor":"Cosine with floor 0.0003",
        "constant_admm":"Constant during ADMM",
        "constant_all":"Constant 0.001 throughout Y training",
    }
    rows = []
    names = []
    for name, label in labels.items():
        tail = run["arms"][name]["history"][-32:]
        for j in (0,1):
            rows.append([item["truth_in_z"][j] for item in tail])
            names.append(f"{label} · feature {j+1}")
    fig, ax = plt.subplots(figsize=(9.5,4.7),layout="constrained")
    colors = ["#e5e8ed","#478b80"]
    ax.imshow(rows,cmap=ListedColormap(colors),vmin=0,vmax=1,aspect="auto")
    ax.set_yticks(range(len(names)),names,fontsize=9)
    ax.set_xticks([0,7,15,23,31],[tail[i]["step"] for i in (0,7,15,23,31)])
    ax.set_xlabel("Y-training step")
    ax.set_title("XOR · 512 features · seed 4, fold 0 · last 32 updates of Z")
    for i in (1.5,3.5,5.5):
        ax.axhline(i,color="white",lw=2)
    ax.spines[:].set_visible(False)
    ax.legend(handles=[Patch(color=c,label=label) for c,label in zip(colors,("Zero in Z","Retained in Z"),strict=True)],
              loc="upper center",bbox_to_anchor=(.5,-.18),ncol=2,frameon=False)
    for suffix in (".svg",".png"):
        fig.savefig(output.with_suffix(suffix),dpi=160)
    svg = output.with_suffix(".svg")
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text(encoding="utf-8").splitlines()) + "\n",
                   encoding="utf-8")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    plot(args.source,args.out)
