import os
import numpy as np
import matplotlib.pyplot as plt

from sklearn.manifold import TSNE


def plot_tsne(
    prototypes,
    seen_classes,
    unseen_classes,
    attr_names,
    epoch,
    save_dir="tsne_plots"
):
    """
    prototypes: [K, D]
    """

    os.makedirs(save_dir, exist_ok=True)

    # -----------------------------------------
    # Convert to numpy
    # -----------------------------------------
    prototypes = prototypes.detach().cpu().numpy()

    # -----------------------------------------
    # t-SNE projection
    # -----------------------------------------
    tsne = TSNE(
        n_components=2,
        perplexity=10,
        random_state=42,
        init="pca"
    )

    reduced = tsne.fit_transform(prototypes)

    # -----------------------------------------
    # Plot
    # -----------------------------------------
    plt.figure(figsize=(12, 10))

    # ---------------- Seen ----------------
    for idx in seen_classes:

        x, y = reduced[idx]

        plt.scatter(
            x,
            y,
            c="blue",
            marker="o"
        )

        plt.text(
            x,
            y,
            attr_names[idx],
            fontsize=8,
            color="blue"
        )

    # ---------------- Unseen ----------------
    for idx in unseen_classes:

        x, y = reduced[idx]

        plt.scatter(
            x,
            y,
            c="red",
            marker="x"
        )

        plt.text(
            x,
            y,
            attr_names[idx],
            fontsize=8,
            color="red"
        )

    plt.title(f"Prototype t-SNE - Epoch {epoch}")

    plt.tight_layout()

    save_path = os.path.join(
        save_dir,
        f"epoch_{epoch}.png"
    )

    plt.savefig(save_path)

    plt.close()

    print(f"Saved t-SNE plot to {save_path}")