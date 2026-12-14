"""Estimate P(Y=1) from Cut.csv. Run: python analyse_cut.py /path/to/Cut.csv"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from input_data import load_input
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 411


def scores(y, prob):
    """Report ranking, probability error and errors at the prespecified 0.5 cutoff."""
    # Fix label order so counts retain their meaning across evaluation sets.
    tn, fp, fn, tp = confusion_matrix(y, prob >= .5, labels=[0, 1]).ravel()
    return dict(AP=average_precision_score(y, prob), AUC=roc_auc_score(y, prob),
                Brier=brier_score_loss(y, prob), TN=tn, FP=fp, FN=fn, TP=tp)


def run(path, output):
    """Fit benchmarks and compute held-out importance for each input or group."""
    raw = load_input(path)
    data = raw.drop_duplicates().reset_index(drop=True)
    y = data.pop('Y')
    if set(y) != {0, 1} or data.isna().any().any():
        raise ValueError('Expected the complete numeric binary classification dataset.')
    # Identical columns carry identical information. Keep their first occurrence.
    x = data.loc[:, data.nunique().gt(1) & ~data.T.duplicated().to_numpy()]
    discs = [c for c in x if c.startswith('Disc ')]
    names = {name: [name] for name in x}
    names['All four disc counters'] = discs
    names['Both A counters'] = [c for c in discs if '-A' in c]
    models = {
        'Prevalence': DummyClassifier(strategy='prior'),
        'Logistic': make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        'Random forest': RandomForestClassifier(n_estimators=240, min_samples_leaf=6,
                                                max_features=.7, random_state=SEED, n_jobs=1)
    }
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    metrics, changes = [], []
    for name, model in models.items():
        prob = np.empty(len(y))
        for fold, (train, test) in enumerate(cv.split(x, y)):
            fitted = clone(model).fit(x.iloc[train], y.iloc[train])
            held = x.iloc[test].copy()
            prob[test] = fitted.predict_proba(held)[:, 1]
            if name != 'Random forest':
                continue
            base = average_precision_score(y.iloc[test], prob[test])
            # Apply the same permutation to all columns in a group to retain
            # within-group relationships. All perturbations are out of sample.
            rng = np.random.default_rng(SEED + fold)
            perms = [rng.permutation(len(test)) for _ in range(8)]
            for group, cols in names.items():
                deltas = []
                for order in perms:
                    permuted = held.copy()
                    permuted[cols] = held[cols].to_numpy()[order]
                    altered = fitted.predict_proba(permuted)[:, 1]
                    deltas.append(base - average_precision_score(y.iloc[test], altered))
                changes.append(dict(factor=group, fold=fold+1, AP_drop=np.mean(deltas)))
        metrics.append(dict(split='Pooled five-fold', model=name, **scores(y, prob)))
        # File order has no documented time unit. Treat its tail as a stress test.
        boundary = int(.8 * len(y))
        fitted = clone(model).fit(x.iloc[:boundary], y.iloc[:boundary])
        tail = fitted.predict_proba(x.iloc[boundary:])[:, 1]
        metrics.append(dict(split='Last 20% in file order', model=name, **scores(y.iloc[boundary:], tail)))
    imp = pd.DataFrame(changes).groupby('factor').AP_drop.agg(['mean','min','max']).sort_values('mean', ascending=False)
    metrics = pd.DataFrame(metrics)
    output.mkdir(parents=True, exist_ok=True)
    imp.to_csv(output / 'importance.csv')
    metrics.to_csv(output / 'performance.csv', index=False)
    print('Raw/unique rows:', len(raw), len(y), 'positive:', y.sum(), 'inputs:', len(x.columns))
    print('Removed columns:', list(data.columns.difference(x.columns)))
    print(metrics.to_string(index=False))
    print(imp.head(12).to_string())
    print('Tail Y rate:', y.iloc[boundary:].mean(), 'training Y rate:', y.iloc[:boundary].mean())
    for col in discs:
        print(col, y.groupby(pd.qcut(x[col], 4), observed=True).agg(['mean','size']).round(4).to_dict('list'))


if __name__ == '__main__':
    # Read the dataset in place and write only aggregate evaluation outputs.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', type=Path)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    run(args.csv, args.output)
