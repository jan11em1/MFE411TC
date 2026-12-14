"""Read the authorised local input and replace process-specific field names."""
from hashlib import sha256
from pathlib import Path

import pandas as pd


def load_input(path):
    """Use positional aliases only with the verified coursework file version."""
    # The digest guards against applying the field map to reordered measurements.
    if sha256(Path(path).read_bytes()).hexdigest() != '55819e9b269b397094bc7d62c8e8717ca9ea96d7801b2ecf129eb70878aa9223':
        raise ValueError('Expected the original assessment CSV with its original field order.')
    frame = pd.read_csv(path)
    labels = ['Y'] + [f'Input {index}' for index in range(1, 24)]
    labels[7] = 'Press-in setting'
    labels[15:19] = ['Disc 1-A', 'Disc 1-B', 'Disc 2-A', 'Disc 2-B']
    frame.columns = labels
    return frame
