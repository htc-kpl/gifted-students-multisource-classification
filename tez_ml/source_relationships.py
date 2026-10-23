"""Private analytical utilities. Return objects in memory; never publish automatically."""
import numpy as np
import pandas as pd


def target_overlaps(binary_targets):
    """Rows must refer to the same participants, columns to the five targets.

    Returns positive-class intersections and number-of-positive-target frequencies.
    These can contain small sensitive cells and are excluded from public results.
    """
    frame = pd.DataFrame(binary_targets)
    if frame.isna().any().any() or not frame.isin([0,1]).all().all():
        raise ValueError('A complete, aligned binary target matrix is required.')
    values = frame.to_numpy(dtype=np.int64)
    overlaps = pd.DataFrame(values.T @ values,index=frame.columns,columns=frame.columns)
    frequencies = pd.Series(values.sum(axis=1)).value_counts().reindex(
        range(frame.shape[1]+1),fill_value=0).sort_index()
    frequencies.index.name = 'number_of_positive_targets'
    frequencies.name = 'participants'
    return overlaps,frequencies


def demographic_target_distribution(groups, labels):
    """Private n, positive n and rate by supplied group; no identity fields needed."""
    groups,labels=np.asarray(groups),np.asarray(labels)
    if groups.ndim!=1 or labels.ndim!=1 or len(groups)!=len(labels):
        raise ValueError('Aligned one-dimensional group and binary target arrays are required.')
    if pd.isna(groups).any() or not np.isin(labels,[0,1]).all():
        raise ValueError('Complete groups and binary labels are required.')
    return pd.DataFrame({'group':groups,'label':labels}).groupby('group').label.agg(
        n='size',positive='sum',positive_rate='mean')
