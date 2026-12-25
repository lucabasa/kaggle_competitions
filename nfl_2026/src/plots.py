import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def plot_player_radar(
    trait_df,
    nfl_id,
    title=None,
    color="#003369",
    fill_alpha=0.95,
    num_ticks=5,
    fixed_range=None,
    ax=None,
):
    """
    Plot all trait columns for a single player.

    Parameters
    ----------
    trait_df : pd.DataFrame
        Must contain nfl_id and trait columns.
    nfl_id : int or str
    """

    row = trait_df.loc[
        trait_df["nfl_id"] == nfl_id
    ]

    if len(row) == 0:
        raise ValueError(
            f"nfl_id {nfl_id} not found"
        )

    row = row.iloc[0]

    trait_cols = [
        c for c in trait_df.columns
        if c != "nfl_id"
    ]

    values = row[trait_cols].values.astype(float)

    n = len(trait_cols)

    angles = np.linspace(
        0,
        2*np.pi,
        n,
        endpoint=False
    )

    angles = np.concatenate(
        [angles, [angles[0]]]
    )

    values = np.concatenate(
        [values, [values[0]]]
    )

    if ax is None:
        fig, ax = plt.subplots(
            figsize=(8, 8),
            subplot_kw={"polar": True}
        )

    ax.plot(
        angles,
        values,
        linewidth=2,
        color=color
    )

    ax.fill(
        angles,
        values,
        alpha=fill_alpha,
        color=color
    )

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(
        [c.replace("_", "\n") for c in trait_cols]
    )

    for label, angle in zip(ax.get_xticklabels(), angles[:-1]):
        angle_deg = np.degrees(angle)

        if 90 < angle_deg < 270:
            label.set_horizontalalignment("right")
        else:
            label.set_horizontalalignment("left")

        max_abs = np.ceil(
            np.abs(values).max()
        )

    max_abs = max(2, max_abs)

    if fixed_range is not None:
        rmin, rmax = fixed_range
    else:
        rmax = max(2, np.ceil(np.abs(values).max()))
        rmin = -rmax

    ax.set_ylim(rmin * 1.15, rmax * 1.15)
    
    # remove radial labels
    ax.set_yticklabels([])


    ax.set_title(
        title or f"Player {nfl_id}",
        pad=40
    )

    ax.yaxis.set_major_locator(plt.MaxNLocator(num_ticks))

    # fig.subplots_adjust(
    #     left=0.15,
    #     right=0.85,
    #     bottom=0.15,
    #     top=0.85
    # )

    return ax


def compare_players_radar(
    trait_df,
    nfl_ids,
    labels=None,
    title=None
):
    """
    Compare multiple players on radar chart.

    Parameters
    ----------
    trait_df : pd.DataFrame

    nfl_ids : list

    labels : dict
        Example:
        {
            123:'Jefferson',
            456:'Chase'
        }
    """

    trait_cols = [
        c for c in trait_df.columns
        if c != "nfl_id"
    ]

    n_traits = len(trait_cols)

    angles = np.linspace(
        0,
        2*np.pi,
        n_traits,
        endpoint=False
    )

    angles = np.concatenate(
        [angles, [angles[0]]]
    )

    fig, ax = plt.subplots(
        figsize=(9, 9),
        subplot_kw={"polar": True}
    )

    for nfl_id in nfl_ids:

        row = trait_df.loc[
            trait_df["nfl_id"] == nfl_id
        ]

        if len(row) == 0:
            continue

        values = (
            row.iloc[0][trait_cols]
            .astype(float)
            .values
        )

        values = np.concatenate(
            [values, [values[0]]]
        )

        player_label = (
            labels.get(nfl_id, str(nfl_id))
            if labels
            else str(nfl_id)
        )

        ax.plot(
            angles,
            values,
            linewidth=2,
            label=player_label
        )

        ax.fill(
            angles,
            values,
            alpha=0.08
        )

    ax.set_xticks(angles[:-1])

    ax.set_xticklabels(
        [c.replace("_", "\n") for c in trait_cols]
    )

    # ax.set_yticks([])
    ax.set_yticklabels([])
    
    ax.legend(
        bbox_to_anchor=(1.25, 1.1)
    )

    if title:
        ax.set_title(title)

    plt.tight_layout()

    return ax


def plot_trait_pairplot(
    trait_df,
    cluster_col=None,
    nfl_id_col="nfl_id",
    sample=None,
    diag_kind="kde",
    height=2.5,
):
    """
    Pairplot of traits.

    Parameters
    ----------
    trait_df : pd.DataFrame
        DataFrame containing traits.

    cluster_col : str or None
        Column containing cluster labels.

    nfl_id_col : str
        Identifier column to exclude.

    sample : int or None
        Random sample size.

    diag_kind : str
        'kde' or 'hist'

    height : float
    """

    df = trait_df.copy()

    if sample is not None and len(df) > sample:
        df = df.sample(sample, random_state=42)

    exclude = {nfl_id_col}
    if cluster_col is not None:
        exclude.add(cluster_col)

    trait_cols = [
        c for c in df.columns
        if c not in exclude
    ]

    plot_df = df[trait_cols].copy()

    if cluster_col is not None:
        plot_df[cluster_col] = df[cluster_col]

        g = sns.pairplot(
            plot_df,
            vars=trait_cols,
            hue=cluster_col,
            diag_kind=diag_kind,
            corner=True,
            height=height,
            plot_kws={"alpha": 0.7, "s": 40},
            palette="tab10"
        )
    else:

        g = sns.pairplot(
            plot_df,
            vars=trait_cols,
            diag_kind=diag_kind,
            corner=True,
            height=height,
            plot_kws={"alpha": 0.7, "s": 40},
        )

    g.fig.suptitle(
        "Trait Pairplot",
        y=1.02
    )

    return g


def plot_gmm_selection(results):

    fig, ax = plt.subplots(
        figsize=(7, 4)
    )

    results["bic"].plot(
        marker="o",
        label="BIC",
        ax=ax
    )

    results["aic"].plot(
        marker="s",
        label="AIC",
        ax=ax
    )

    ax.axvline(
        results["best_k"],
        color="red",
        ls="--",
        label=f"Best K={results['best_k']}"
    )

    ax.set_xlabel("Number of Components")
    ax.set_ylabel("Score")
    ax.legend()

    plt.tight_layout()

    return ax
