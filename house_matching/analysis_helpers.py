import numpy as np
import pandas as pd

blue, teal, terracotta = '#2964A3', '#087E77', '#B85B34'


def set_chart_style():
    import matplotlib.pyplot as plt

    plt.style.use('default')

def plot_distributions(frame, titles, *, xlabel, ylabel, bins=None, categories=None, columns=4):
    import matplotlib.pyplot as plt

    rows = (len(titles) + columns - 1) // columns
    _, axes = plt.subplots(rows, columns, figsize=(3.15 * columns, 2.6 * rows),
                           layout='constrained', squeeze=False)
    for ax, (field, title) in zip(axes.flat, titles.items()):
        values = frame[field]
        if bins is not None and field not in (categories or {}):
            ax.hist(values, bins=bins, color=blue)
            ax.axvline(values.median(), color=terracotta, linewidth=1.5)
        else:
            counts = values.value_counts().sort_index()
            if categories and field in categories:
                counts = pd.Series({label: counts.get(label, 0) for label in categories[field]})
            ax.bar(counts.index.astype(str), counts, color=blue)
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
        ax.grid(axis='y')
    for ax in axes.flat[len(titles):]:
        ax.set_visible(False)
    plt.show()


def baseline_score(frame, distances, limits, priorities, parking_levels):
    distance = frame[distances].to_numpy(dtype=float)
    desired = frame[limits].to_numpy(dtype=float)
    parking = frame['parking'].map(dict(zip(parking_levels, [1, .5, 0]))).to_numpy()
    weights = frame[priorities].to_numpy(dtype=float)
    earned = (np.column_stack([desired / (desired + distance), parking]) * weights).sum(axis=1)
    total = weights.sum(axis=1)
    by_stop = 1 / (1 + frame['stop_m'].to_numpy() / 300)
    return np.divide(earned, total, out=by_stop, where=total > 0)
