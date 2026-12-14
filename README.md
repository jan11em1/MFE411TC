# Prioritising quality review with disc usage counters

Run locally with Python 3.12.2 and the original, authorised coursework CSV. Supply its local path in place of INPUT. File order and input version are checked before analysis. The input file remains outside the repository. Keep generated outputs in the approved assessment workspace.

    python -m pip install -r requirements.txt
    python analyse_cut.py INPUT
    python review_budget.py INPUT
    python plot_factors.py INPUT

The first script writes performance.csv and importance.csv. The second writes review_budget.csv. The third reads importance.csv alongside the script and writes factors.png and quartiles.png. The default output location supports the three commands in sequence. The report uses seed 411 and the stored CSV order after deduplication. The four-counter logistic model uses Disc 1-A, 1-B, 2-A and 2-B, in their original counter order. In the 20% high-use test it retrieves 102 positives in 102 reviews. The forest retrieves 72. Recheck the source version if these values differ. The random review baseline is an expectation and may be fractional.

Only the program, documentation and dependency pins are intended for the repository. The ignore file excludes generated results and local data by default. AI assistance contributed to development and report drafting. 