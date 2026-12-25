import pandas as pd
import numpy as np

import tubesml as tml


def compute_trait_score(df, positive=None, negative=None, normalize_weights=True):
    """
    Compute a single trait score.

    Parameters
    ----------
    df : pd.DataFrame
        Data already standardized (z-scored).
    positive : dict
        {"feature": weight}
    negative : dict
        {"feature": weight}
    normalize_weights : bool
        Whether to normalize weights to sum to 1.

    Returns
    -------
    pd.Series
    """

    positive = positive or {}
    negative = negative or {}

    score = pd.Series(0.0, index=df.index)

    # --------------------------
    # positive features
    # --------------------------

    if len(positive):

        cols = [c for c in positive if c in df.columns]

        if len(cols):

            w = np.array([positive[c] for c in cols], dtype=float)

            if normalize_weights:
                w = w / w.sum()

            score += (
                df[cols]
                .mul(w, axis=1)
                .sum(axis=1)
            )

    # --------------------------
    # negative features
    # --------------------------

    if len(negative):

        cols = [c for c in negative if c in df.columns]

        if len(cols):

            w = np.array([negative[c] for c in cols], dtype=float)

            if normalize_weights:
                w = w / w.sum()

            score -= (
                df[cols]
                .mul(w, axis=1)
                .sum(axis=1)
            )

    return score


def compute_role_traits(
    df,
    role,
    role_traits,
    normalize_traits=True,
    normalize_weights=True
):
    """
    Compute all traits for a specific role.

    Parameters
    ----------
    df : pd.DataFrame
        Feature dataframe (already z-scored).
    role : str
        Example: 'WR', 'OL', 'EDGE', 'DB', 'TE'
    role_traits : dict
        ROLE_TRAITS dictionary.
    normalize_traits : bool
        Z-score the resulting trait scores.
    normalize_weights : bool
        Normalize positive/negative weights.

    Returns
    -------
    pd.DataFrame
        One column per trait.
    """

    if role not in role_traits:
        raise ValueError(
            f"Role '{role}' not found. "
            f"Available: {list(role_traits.keys())}"
        )

    nfl_ids = df["nfl_id"]

    scaler = tml.DfScaler()
    scaled = scaler.fit_transform(df[[c for c in df if c != "nfl_id"]])

    traits = pd.DataFrame(index=df.index)

    for trait_name, trait_def in role_traits[role].items():

        traits[trait_name] = compute_trait_score(
            scaled,
            positive=trait_def.get("positive", {}),
            negative=trait_def.get("negative", {}),
            normalize_weights=normalize_weights
        )

    if normalize_traits:

        traits = (
            traits - traits.mean()
        ) / traits.std(ddof=0)

    traits["nfl_id"] = nfl_ids

    return traits


def check_traits(pca, traits):
    tmp = pd.merge(pca, traits, on="nfl_id")
    
    corr = tmp.corr()
    
    pca_cols = [c for c in corr.columns if c.startswith("pca_")]
    
    for trait in traits.columns:
        if trait == "nfl_id":
            continue
    
        print(f"\n{trait}")
    
        print(
            corr.loc[pca_cols, trait]
            .sort_values(key=lambda s: s.abs(), ascending=False)
            .head(3)
        )
        