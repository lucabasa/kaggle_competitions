import pandas as pd

from sklearn.pipeline import Pipeline

import tubesml as tml

from src.omega_features import extract_omega_features
from src.kinetic_features import extract_speed_accel_features
from src.path_features import extract_path_features
from src.pca_features import CorrelationFilter

ROUTE_FAMILY = {
    "GO": "vertical",
    "POST": "vertical",
    "CORNER": "vertical",

    "SLANT": "break",
    "IN": "break",
    "OUT": "break",
    "HITCH": "break",

    "CROSS": "horizontal",
    "FLAT": "horizontal",
    "SCREEN": "horizontal",
    "ANGLE": "horizontal",
    "WHEEL": "horizontal",
}


def extract_episode(
    tracking_df,
    start_event,
    end_events,
    max_seconds=None,
):
    """
    Extract rows between start event and first occurrence
    of any end event.

    Optionally truncate the episode after max_seconds
    from the start event.
    """

    df = tracking_df.sort_values("time").reset_index(drop=True)

    start_idx = df.index[df["event"] == start_event]

    if len(start_idx) == 0:
        return None

    start_idx = start_idx[0]

    start_time = df.loc[start_idx, "time"]

    after = df.loc[start_idx:]

    end_candidates = after.index[
        after["event"].isin(end_events)
    ]

    if len(end_candidates) == 0:
        return None

    end_idx = end_candidates[0]

    episode = df.loc[start_idx:end_idx].copy()

    if max_seconds is not None:
        cutoff_time = start_time + pd.Timedelta(seconds=max_seconds)

        episode = episode[
            episode["time"] <= cutoff_time
        ].copy()

        if len(episode) == 0:
            return None

    return episode


def add_season_number(episodes, players):

    df = episodes.copy()

    df["season"] = df['game_id'].astype(str).str[:4].astype(int)
    
    df = pd.merge(df, players[["nfl_id", "draft_year"]], on="nfl_id")

    df["season_n"] = df["season"] - df["draft_year"] + 1

    return df.drop(["season", "draft_year"], axis=1)


def split_by_season_n(episodes):
    result = {}
    for n in range(1, 5):
        result[f"season_{n}"] = episodes[episodes["season_n"] == n].copy().drop(["season_n"], axis=1)

    return result


def build_wr_episodes(
    tracking,
    plays,
    max_seconds=None,
    verbose=True
):
    """
    Extract WR route-running episodes.

    Parameters
    ----------
    tracking : pd.DataFrame
    plays : pd.DataFrame
    max_seconds : float or None
        Truncate episodes to the first N seconds
        after ball snap.
    verbose : bool

    Returns
    -------
    pd.DataFrame
    """

    wr_positions = [
        "WR",
        "SLOT_WR",
    ]

    wr_plays = plays[
        plays["lined_up_position"]
        .isin(wr_positions)
    ]

    episodes = []

    merge_cols = [
        "game_id",
        "play_id",
        "nfl_id",
    ]

    for key, play_df in tracking.groupby(
        merge_cols
    ):

        game_id, play_id, nfl_id = key

        meta = wr_plays[
            (wr_plays["game_id"] == game_id)
            &
            (wr_plays["play_id"] == play_id)
            &
            (wr_plays["nfl_id"] == nfl_id)
        ]

        if len(meta) == 0:
            continue

        route = (
            meta["route_ran"]
            .iloc[0]
        )

        if pd.isna(route):
            continue

        episode = extract_episode(
            play_df,
            start_event="ball_snap",
            end_events=[
                "pass_forward",
                "pass_arrived",
            ],
            max_seconds=max_seconds,
        )

        if episode is None:
            continue

        duration = (
            episode["time"].max()
            - episode["time"].min()
        )

        if isinstance(
            duration,
            pd.Timedelta
        ):
            duration = (
                duration.total_seconds()
            )

        episode[
            "episode_duration"
        ] = duration

        episode["route_ran"] = route

        episode["context"] = (
            ROUTE_FAMILY.get(
                route,
                "other"
            )
        )

        episodes.append(
            episode
        )

    if len(episodes) == 0:
        return pd.DataFrame()

    res = pd.concat(
        episodes,
        ignore_index=True
    )

    if verbose:

        print(
            "\nContext distribution"
        )

        print(
            res["context"]
            .value_counts(
                dropna=False
            )
        )

        print(
            "\nEpisode duration summary"
        )

        print(
            res.groupby(
                [
                    "game_id",
                    "play_id",
                    "nfl_id",
                ]
            )[
                "episode_duration"
            ]
            .first()
            .describe()
        )

    return res


def build_db_episodes(
    tracking,
    plays,
    max_seconds=None,
    verbose=True
):
    """
    Extract DB coverage episodes.

    Parameters
    ----------
    tracking : pd.DataFrame
    plays : pd.DataFrame
    max_seconds : float or None
        Truncate episodes to the first N seconds
        after ball snap.
    verbose : bool

    Returns
    -------
    pd.DataFrame
    """

    db_positions = [
        "CB",
        "SLOT_CB",
        "HIGH_SAFETY",
        "BOX_SAFETY",
    ]

    db_plays = plays[
        plays["lined_up_position"]
        .isin(db_positions)
    ]

    episodes = []

    for key, play_df in tracking.groupby(
        ["game_id", "play_id", "nfl_id"]
    ):

        meta = db_plays.loc[
            (db_plays["game_id"] == key[0])
            &
            (db_plays["play_id"] == key[1])
            &
            (db_plays["nfl_id"] == key[2])
        ]

        if len(meta) == 0:
            continue

        episode = extract_episode(
            play_df,
            start_event="ball_snap",
            end_events=[
                "pass_forward",
                "pass_arrived",
            ],
            max_seconds=max_seconds,
        )

        if episode is None:
            continue

        duration = (
            episode["time"].max()
            - episode["time"].min()
        )

        if isinstance(
            duration,
            pd.Timedelta
        ):
            duration = (
                duration.total_seconds()
            )

        episode[
            "episode_duration"
        ] = duration

        coverage = meta[
            "team_coverage_man_zone"
        ].iloc[0]

        episode["context"] = coverage

        episodes.append(
            episode
        )

    if len(episodes) == 0:
        return pd.DataFrame()

    res = pd.concat(
        episodes,
        ignore_index=True
    )

    res = res.dropna(
        subset=["context"]
    )

    if verbose:

        print(
            "\nContext distribution"
        )

        print(
            res["context"]
            .value_counts(
                dropna=False
            )
        )

        print(
            "\nEpisode duration summary"
        )

        print(
            res.groupby(
                [
                    "game_id",
                    "play_id",
                    "nfl_id"
                ]
            )[
                "episode_duration"
            ]
            .first()
            .describe()
        )

    return res


def build_ol_episodes(
    tracking,
    plays,
    max_seconds=None,
    verbose=True
):
    """
    Extract OL pass-protection episodes.

    Parameters
    ----------
    tracking : pd.DataFrame
    plays : pd.DataFrame
    max_seconds : float or None
        Truncate episodes to the first N seconds
        after ball snap.
    verbose : bool

    Returns
    -------
    pd.DataFrame
    """

    ol_pos = [
        "T",
        "G",
        "C",
        "INTERIOR_LINE",
        "EXTRA_OL",
    ]

    plays_ol = plays[
        plays["lined_up_position"].isin(ol_pos)
    ]

    plays_ol = plays_ol[
        plays_ol["pressure_allowed"].notna()
    ]

    episodes = []

    for key, play_df in tracking.groupby(
        ["game_id", "play_id", "nfl_id"]
    ):

        meta = plays_ol.loc[
            (plays_ol["game_id"] == key[0])
            &
            (plays_ol["play_id"] == key[1])
            &
            (plays_ol["nfl_id"] == key[2])
        ]

        if len(meta) == 0:
            continue

        episode = extract_episode(
            play_df,
            start_event="ball_snap",
            end_events=[
                "pass_forward",
                "qb_sack",
            ],
            max_seconds=max_seconds
        )

        if episode is None:
            continue

        duration = (
            episode["time"].max()
            - episode["time"].min()
        )

        if isinstance(duration, pd.Timedelta):
            duration = duration.total_seconds()

        episode["episode_duration"] = duration

        episode["context"] = (
            "pressure"
            if meta["pressure_allowed"].iloc[0]
            else "clean"
        )

        episodes.append(episode)

    if len(episodes) == 0:
        return pd.DataFrame()

    res = pd.concat(
        episodes,
        ignore_index=True
    )

    if verbose:

        print(
            "\nContext distribution"
        )
        print(
            res["context"]
            .value_counts(dropna=False)
        )

        print(
            "\nEpisode duration summary"
        )
        print(
            res.groupby(
                ["game_id", "play_id", "nfl_id"]
            )["episode_duration"]
            .first()
            .describe()
        )

    return res


def build_dl_episodes(
    tracking,
    plays,
    max_seconds=None,
    verbose=True
):
    """
    Extract DL pass-rush episodes.

    Parameters
    ----------
    tracking : pd.DataFrame
    plays : pd.DataFrame
    max_seconds : float or None
        Truncate episodes to the first N seconds
        after ball snap.
    verbose : bool

    Returns
    -------
    pd.DataFrame
    """

    dl_pos = [
        "EDGE",
        "OLB",
    ]

    dl_plays = plays[
        plays["lined_up_position"]
        .isin(dl_pos)
    ]

    episodes = []

    for key, play_df in tracking.groupby(
        ["game_id", "play_id", "nfl_id"]
    ):

        meta = dl_plays.loc[
            (dl_plays["game_id"] == key[0])
            &
            (dl_plays["play_id"] == key[1])
            &
            (dl_plays["nfl_id"] == key[2])
        ]

        if len(meta) == 0:
            continue

        episode = extract_episode(
            play_df,
            start_event="ball_snap",
            end_events=[
                "pass_forward",
                "qb_sack",
            ],
            max_seconds=max_seconds,
        )

        if episode is None:
            continue

        duration = (
            episode["time"].max()
            - episode["time"].min()
        )

        if isinstance(
            duration,
            pd.Timedelta
        ):
            duration = (
                duration.total_seconds()
            )

        episode[
            "episode_duration"
        ] = duration

        # keep generic so future contexts
        # can easily be added
        episode["context"] = "play"

        episodes.append(
            episode
        )

    if len(episodes) == 0:
        return pd.DataFrame()

    res = pd.concat(
        episodes,
        ignore_index=True
    )

    if verbose:

        print(
            "\nContext distribution"
        )

        print(
            res["context"]
            .value_counts(
                dropna=False
            )
        )

        print(
            "\nEpisode duration summary"
        )

        print(
            res.groupby(
                [
                    "game_id",
                    "play_id",
                    "nfl_id"
                ]
            )[
                "episode_duration"
            ]
            .first()
            .describe()
        )

    return res


def build_te_route_episodes(
    tracking,
    plays,
    max_seconds=None,
    verbose=True
):
    """
    Extract TE route-running episodes.

    Parameters
    ----------
    tracking : pd.DataFrame
    plays : pd.DataFrame
    max_seconds : float or None
        Truncate episodes to the first N seconds
        after ball snap.
    verbose : bool

    Returns
    -------
    pd.DataFrame
    """

    te_plays = plays[
        (plays["lined_up_position"] == "TE")
        &
        (plays["route_ran"].notna())
    ]

    episodes = []

    for key, play_df in tracking.groupby(
        ["game_id", "play_id", "nfl_id"]
    ):

        game_id, play_id, nfl_id = key

        meta = te_plays[
            (te_plays["game_id"] == game_id)
            &
            (te_plays["play_id"] == play_id)
            &
            (te_plays["nfl_id"] == nfl_id)
        ]

        if len(meta) == 0:
            continue

        episode = extract_episode(
            play_df,
            start_event="ball_snap",
            end_events=[
                "pass_forward",
                "pass_arrived",
            ],
            max_seconds=max_seconds,
        )

        if episode is None:
            continue

        duration = (
            episode["time"].max()
            - episode["time"].min()
        )

        if isinstance(
            duration,
            pd.Timedelta
        ):
            duration = (
                duration.total_seconds()
            )

        episode[
            "episode_duration"
        ] = duration

        episode["role"] = "receiving"

        route = (
            meta["route_ran"]
            .iloc[0]
        )

        episode["route_ran"] = route

        episode["context"] = (
            ROUTE_FAMILY.get(
                route,
                "other"
            )
        )

        episodes.append(
            episode
        )

    if len(episodes) == 0:
        return pd.DataFrame()

    res = pd.concat(
        episodes,
        ignore_index=True
    )

    if verbose:

        print(
            "\nContext distribution"
        )

        print(
            res["context"]
            .value_counts(
                dropna=False
            )
        )

        print(
            "\nEpisode duration summary"
        )

        print(
            res.groupby(
                [
                    "game_id",
                    "play_id",
                    "nfl_id"
                ]
            )[
                "episode_duration"
            ]
            .first()
            .describe()
        )

    return res


def preprocess_nfl_episodes(
    episode_df,
    feature_funcs=None,
):
    """
    NFL equivalent of preprocess().

    Outputs
    -------
    episode_features : pd.DataFrame
        One row per player-context-game-play.

    context_summary : pd.DataFrame
        One row per player with:

        - context counts
        - context ratios
        - episode duration summaries
    """

    if feature_funcs is None:

        feature_funcs = [
            extract_omega_features,
            extract_speed_accel_features,
            extract_path_features,
        ]

    group_cols = [
        "nfl_id",
        "context",
        "game_id",
        "play_id",
    ]

    feature_frames = []

    for func in feature_funcs:

        feat = (
            episode_df
            .groupby(group_cols)
            .apply(
                func,
                include_groups=False,
            )
            .reset_index()
        )

        feature_frames.append(feat)

    result = feature_frames[0]

    for feat in feature_frames[1:]:

        result = result.merge(
            feat,
            on=group_cols,
            how="inner",
        )

    # ----------------------------------
    # episode durations
    # ----------------------------------

    duration_df = (
        episode_df
        .groupby(group_cols)["episode_duration"]
        .first()
        .reset_index()
    )

    result = result.merge(
        duration_df,
        on=group_cols,
        how="left",
    )

    # ----------------------------------
    # context counts
    # ----------------------------------

    context_counts = (
        result
        .groupby(
            ["nfl_id", "context"]
        )
        .size()
        .unstack(fill_value=0)
    )

    context_ratios = (
        context_counts
        .div(
            context_counts.sum(axis=1),
            axis=0,
        )
    )

    context_counts.columns = [
        f"{c}_count"
        for c in context_counts.columns
    ]

    context_ratios.columns = [
        f"{c}_ratio"
        for c in context_ratios.columns
    ]

    # ----------------------------------
    # duration summaries
    # ----------------------------------

    duration_summary = (
        result
        .groupby("nfl_id")[
            "episode_duration"
        ]
        .agg(
            mean_episode_duration="mean",
            median_episode_duration="median",
            std_episode_duration="std",
            min_episode_duration="min",
            max_episode_duration="max",
        )
    )

    context_summary = pd.concat(
        [
            context_counts,
            context_ratios,
            duration_summary,
        ],
        axis=1,
    ).reset_index()

    return result, context_summary


OM_AGG = {
    'omega_mean': 'mean',
    'omega_abs_mean': 'mean',
    'omega_max': 'max',
    'omega_min': 'min',
    'omega_abs_max': 'max',
    'mean_turn_duration': 'mean',
    'max_turn_duration': 'max',
    'right_turn_mean': 'mean',
    'left_turn_mean': 'mean',
    'right_turn_max': 'max',
    'left_turn_max': 'max',
    'peak_sustained_turn': 'max',
    'mean_abs_angular_accel': 'mean',
    'max_abs_angular_accel': 'max',
    'omega_std': 'mean',
    'angular_accel_std': 'mean',
    'right_turn_fraction': 'mean',
    'left_turn_fraction': 'mean',
    'turn_bias': 'mean',
    'turn_activity': 'max',
    'hard_turn_activity': 'max',
    'n_turns': 'max',
}

PA_AGG = {
    'total_distance': 'max',
    'displacement': 'max',
    'movement_efficiency': 'mean',
    'movement_eccess': 'min',
    'mean_curvature': 'mean',
    'max_curvature': 'max',
    'std_curvature': 'mean',
    'traj_smoothness': 'mean'
}


def make_context_features(data):
    CONTEXT_AGG = {}

    for col in data.columns:
    
        if col in [
            "nfl_id",
            "context",
            "game_id",
            "play_id"
        ]:
            continue
    
        if col in OM_AGG:
            CONTEXT_AGG[col] = OM_AGG[col]
    
        elif col in PA_AGG:
            CONTEXT_AGG[col] = PA_AGG[col]
    
        else:
            CONTEXT_AGG[col] = "mean"
    
    context_features = (
       data
        .groupby(
            ["nfl_id", "context"]
        )
        .agg(CONTEXT_AGG)
        .reset_index()
    )
    
    return context_features


def add_counts(features, episodes):
    episode_counts = pd.DataFrame(
        episodes[
            ["nfl_id", "game_id", "play_id"]
        ]
        .drop_duplicates()
        .groupby("nfl_id")
        .size(),
        columns=["count"]
    )

    return pd.merge(features, episode_counts, on="nfl_id", how="left")


def build_te_blocking_episodes(
    tracking,
    plays
):

    te_block = plays[
        (plays["lined_up_position"] == "TE")
        &
        (plays["route_ran"].isna())
    ]

    episodes = []

    for key, play_df in tracking.groupby(
        ["game_id","play_id","nfl_id"]
    ):

        game_id, play_id, nfl_id = key

        meta = te_block[
            (te_block["game_id"] == game_id)
            &
            (te_block["play_id"] == play_id)
            &
            (te_block["nfl_id"] == nfl_id)
        ]

        if len(meta) == 0:
            continue

        episode = extract_episode(
            play_df,
            start_event="ball_snap",
            end_events=[
                "pass_forward",
                "qb_sack"
            ]
        )

        if episode is None:
            continue

        episode["role"] = "blocking"

        episodes.append(
            episode
        )

    return pd.concat(
        episodes,
        ignore_index=True
    )


def aggregate_nfl_contexts(
    context_df,
    context_summary=None,
):
    """
    Aggregate episode-level NFL features into one row per player.

    Parameters
    ----------
    context_df : pd.DataFrame
        Output from preprocess_nfl_episodes()[0].
        Expected columns include:

        nfl_id
        context
        game_id
        play_id

        plus movement features.

    context_summary : pd.DataFrame or None
        Optional output from preprocess_nfl_episodes()[1].
        Contains context ratios/counts and duration statistics.

    Returns
    -------
    pd.DataFrame
        One row per player.
    """

    print(f"Initial shape: {context_df.shape}")

    metadata_cols = {
        "nfl_id",
        "context",
        "game_id",
        "play_id",
        "episode_duration",
    }

    feature_cols = [
        c
        for c in context_df.columns
        if c not in metadata_cols
    ]

    proc_pipe = Pipeline(
        [
            (
                "impute",
                tml.DfImputer(
                    strategy="median"
                )
            ),
            (
                "corr_filter",
                CorrelationFilter(
                    threshold=0.9
                )
            ),
        ]
    )

    filtered = proc_pipe.fit_transform(
        context_df[feature_cols]
    )

    feature_cols = filtered.columns.tolist()

    print(
        f"feature cols after filtering: {len(feature_cols)}"
    )

    out = []

    for nfl_id, player_df in context_df.groupby(
        "nfl_id"
    ):

        row = {
            "nfl_id": nfl_id
        }

        for feature in feature_cols:

            vals = (
                player_df[feature]
                .dropna()
            )

            if len(vals) == 0:
                continue

            row[
                f"{feature}_min"
            ] = vals.min()

            row[
                f"{feature}_mean"
            ] = vals.mean()

            row[
                f"{feature}_max"
            ] = vals.max()

            row[
                f"{feature}_std"
            ] = vals.std()

        out.append(row)

    res = pd.DataFrame(out)

    std_cols = [
        c
        for c in res.columns
        if c.endswith("_std")
    ]

    if len(std_cols):
        res[std_cols] = (
            res[std_cols]
            .fillna(0)
        )

    # ----------------------------------
    # merge diagnostic metadata
    # ----------------------------------

    if context_summary is not None:

        res = res.merge(
            context_summary,
            on="nfl_id",
            how="left"
        )

    print(
        f"Final shape: {res.shape}"
    )

    return res
