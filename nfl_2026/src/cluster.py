from sklearn.mixture import GaussianMixture
from sklearn.pipeline import Pipeline

import pandas as pd
import numpy as np

import umap

import tubesml as tml


def fit_gmm_auto(
    X,
    k_range=range(1, 9),
    covariance_type="full",
    random_state=42,
):
    """
    Fit multiple GMMs and select K using BIC.

    Parameters
    ----------
    X : pd.DataFrame or np.ndarray

    k_range : iterable
        Number of mixture components to test

    covariance_type : str
        {'full', 'diag', 'tied', 'spherical'}

    random_state : int

    Returns
    -------
    dict
    """

    bics = []
    aics = []
    models = {}

    scaler = tml.DfScaler()
    X_scaled = scaler.fit_transform(X)

    for k in k_range:

        gmm = GaussianMixture(
            n_components=k,
            covariance_type=covariance_type,
            random_state=random_state,
            n_init=20,
        )

        gmm.fit(X_scaled)

        models[k] = gmm

        bics.append(gmm.bic(X_scaled))
        aics.append(gmm.aic(X_scaled))

    best_k = list(k_range)[np.argmin(bics)]
    best_model = models[best_k]

    labels = best_model.predict(X_scaled)

    probs = best_model.predict_proba(X_scaled)

    embedding = umap.UMAP(
        n_neighbors=15,
        min_dist=0.2,
        random_state=42
    ).fit_transform(
        X_scaled[[c for c in X_scaled if c != "nfl_id"]]
    )


    return {
        "best_k": best_k,
        "best_model": best_model,
        "labels": labels,
        "probabilities": probs,
        "bic": pd.Series(
            bics,
            index=list(k_range),
            name="BIC",
        ),
        "aic": pd.Series(
            aics,
            index=list(k_range),
            name="AIC",
        ),
        "embedding": embedding
    }