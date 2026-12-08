"""Table helpers based on pandas."""
from samplelib.stats import zscore


def summarize(df, column):
    return df[column].describe()


def group_means(df, key, column):
    return df.groupby(key)[column].mean()


def add_zscore(df, column):
    out = df.copy()
    out[column + "_z"] = zscore(out[column])
    return out


def drop_outliers(df, column, limit=3.0):
    z = zscore(df[column])
    return df[abs(z) <= limit].reset_index(drop=True)
