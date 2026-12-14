"""Evaluate quality-review queues at fixed inspection capacity on local Cut.csv."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from input_data import load_input
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from analyse_cut import SEED


def review_counts(target, risk, slots):
    """Average over random tie-breaking at the cutoff; do not use CSV order."""
    # Split remaining slots proportionally among records tied at the boundary.
    cutoff = np.partition(risk, -slots)[-slots]
    higher = risk > cutoff
    tied = risk == cutoff
    return target[higher].sum() + (slots - higher.sum()) * target[tied].mean()


def evaluate(csv_path, output):
    """Fit each ranking rule on the same partitions and compare equal review quotas."""
    data = load_input(csv_path).drop_duplicates().reset_index(drop=True)
    target = data.pop('Y')
    if set(target.unique()) != {0, 1} or not np.isfinite(data).all().all():
        raise ValueError('Expected finite process measurements and a binary target.')
    counters = [c for c in data if c.startswith('Disc ')]
    logistic = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    forest = RandomForestClassifier(n_estimators=240, min_samples_leaf=6,
                                    max_features=.7, random_state=SEED, n_jobs=1)
    boundary = int(.8 * len(target))
    splits = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(data, target))
    protocols = {'Matched folds': splits,
                 'High-use tail': [(np.arange(boundary), np.arange(boundary, len(target)))]}
    rows = []
    for protocol, partitions in protocols.items():
        for fold, (train, test) in enumerate(partitions, start=1):
            x_train = data.iloc[train]
            # Choose variable, non-identical measurements using training records alone.
            features = x_train.columns[x_train.nunique().gt(1) & ~x_train.T.duplicated().to_numpy()]
            specifications = [('Random inspection', None, []),
                              ('Counter logistic', logistic, counters),
                              ('Full logistic', logistic, features),
                              ('Full forest', forest, features)]
            y_test = target.iloc[test].to_numpy()
            for name, model, fields in specifications:
                if model is None:
                    risk = np.zeros(len(test))  # Every item is tied under random inspection.
                else:
                    fit = clone(model).fit(x_train[fields], target.iloc[train])
                    risk = fit.predict_proba(data.iloc[test][fields])[:, 1]
                for percent in (5, 10, 20):
                    slots = max(1, len(test) * percent // 100)
                    hits = review_counts(y_test, risk, slots)
                    rows.append([protocol, fold, name, percent, len(test), slots, y_test.sum(), hits])
    details = pd.DataFrame(rows, columns=['protocol','fold','model','budget_pct','records',
                                          'reviews','positives','expected_found'])
    totals = details.groupby(['protocol','budget_pct','model'])[[
        'records','reviews','positives','expected_found']].sum()
    totals['precision'] = totals.expected_found / totals.reviews
    totals['recall'] = totals.expected_found / totals.positives
    totals['missed'] = totals.positives - totals.expected_found
    output.mkdir(parents=True, exist_ok=True)
    totals.to_csv(output / 'review_budget.csv')
    print(totals.round(3).to_string())


if __name__ == '__main__':
    # Read the dataset in place and write only aggregate evaluation outputs.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', type=Path)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    evaluate(args.csv, args.output)
