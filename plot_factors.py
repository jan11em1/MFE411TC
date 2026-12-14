"""Plot held-out factor importance and observed event rates by disc usage."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

from input_data import load_input

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('csv', type=Path)
args = parser.parse_args()
folder = Path(__file__).resolve().parent
importance = pd.read_csv(folder / 'importance.csv', index_col='factor')
data = load_input(args.csv).drop_duplicates()
names = ['Disc 1-B', 'Disc 2-B',
         'Press-in setting']
# Quartiles are computed separately for each counter on distinct profiles.
colors = ['#155875', '#c56a31', '#637c70']
fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.8), layout='constrained')
axes[0].set_title('Predictive importance', loc='left', weight='bold')
for i, name in enumerate(names):
    value = importance.loc[name, 'mean']
    axes[0].barh(i, value, color=colors[i], height=.6)
    axes[0].text(value+.006, i, f'{value:.3f}', va='center')
axes[0].set_yticks(range(3), ['Disc 1-B','Disc 2-B','Press-in setting'])
axes[0].invert_yaxis()
axes[0].set(xlim=(0,.37), xlabel='Mean decrease in held-out average precision')
axes[1].set_title('Observed frequency of Y = 1', loc='left', weight='bold')
for name, label, color in zip(names[:2], ['Disc 1-B','Disc 2-B'], colors):
    rates = data.groupby(pd.qcut(data[name],4), observed=True).Y.mean()
    axes[1].plot(range(1,5), 100*rates, marker='o', label=label, color=color)
axes[1].set(xticks=range(1,5), xlabel='Disc usage quartile (1 = lowest)', ylabel='Records with Y = 1 (%)', ylim=(0,75))
axes[1].legend(frameon=False)
for ax in axes:
    ax.spines[['top','right']].set_visible(False)
fig.savefig(folder / 'factors.png', dpi=180)

# Generate the single-column report figure directly from the same grouped data.
fig, ax = plt.subplots(figsize=(3.5, 2.35), layout='constrained')
for name, marker, color in zip(names[:2], ['o','s'], colors):
    positive_rate = data.groupby(pd.qcut(data[name], 4), observed=True).Y.mean()
    ax.plot(range(1, 5), 100 * positive_rate, label=name, color=color, marker=marker)
ax.set(xticks=range(1, 5), xlabel='Usage quartile', ylabel='Positive profiles (%)', ylim=(0, 75))
ax.legend(frameon=False, fontsize=8)
ax.spines[['top','right']].set_visible(False)
fig.savefig(folder / 'quartiles.png', dpi=220)
