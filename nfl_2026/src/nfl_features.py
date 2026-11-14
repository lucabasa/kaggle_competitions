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
):
    """
    Extract rows between start event and first
    occurrence of any end event for one player/play.
    """

    df = tracking_df.sort_values("time")

    start_idx = df.index[df["event"] == start_event]

    if len(start_idx) == 0:
        return None

    start_idx = start_idx[0]

    after = df.loc[start_idx:]

    end_candidates = after.index[
        after["event"].isin(end_events)
    ]

    if len(end_candidates) == 0:
        return None

    end_idx = end_candidates[0]

    return df.loc[start_idx:end_idx].copy()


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
    verbose=True
):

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
        "nfl_id"
    ]

    for key, play_df in tracking.groupby(merge_cols):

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

        route = meta["route_ran"].iloc[0]

        if pd.isna(route):
            continue

        episode = extract_episode(
            play_df,
            start_event="ball_snap",
            end_events=[
                "pass_forward",
                "pass_arrived"
            ]
        )

        if episode is None:
            continue

        episode["route_ran"] = route
        episode["context"] = (
            ROUTE_FAMILY.get(
                route,
                "other"
            )
        )

        episodes.append(episode)

    res = pd.concat(episodes, ignore_index=True)

    if verbose:
        print(res["context"].value_counts(dropna=False))

    return res


def build_db_episodes(
    tracking,
    plays,
    verbose=True
):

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
        ["game_id","play_id","nfl_id"]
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
            "ball_snap",
            [
                "pass_forward",
                "pass_arrived"
            ]
        )

        if episode is None:
            continue

        coverage = meta[
            "team_coverage_man_zone"
        ].iloc[0]

        episode["context"] = coverage

        episodes.append(episode)

    res = pd.concat(episodes, ignore_index=True)

    res = res.dropna(subset=["context"])
    
    if verbose:
        print(res["context"].value_counts(dropna=False))

    return res


def build_ol_episodes(
    tracking,
    plays,
    verbose=True
):

    ol_pos = [
        "T",
        "G",
        "C",
        "INTERIOR_LINE",
        "EXTRA_OL",
    ]

    plays_ol = plays[
        plays["lined_up_position"]
        .isin(ol_pos)
    ]
    plays_ol = plays_ol[
        plays_ol["pressure_allowed"].notna()
    ]

    episodes = []

    for key, play_df in tracking.groupby(
        ["game_id","play_id","nfl_id"]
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
            "ball_snap",
            [
                "pass_forward",
                "qb_sack",
            ]
        )

        if episode is None:
            continue

        episode["context"] = (
            meta["pressure_allowed"]
            .iloc[0]
        )

        episodes.append(
            episode
        )

    res = pd.concat(episodes, ignore_index=True)
    
    res["context"] = res["context"].map({False: "clean", True: "pressure"})
    
    if verbose:
        print(res["context"].value_counts(dropna=False))

    return res


def build_dl_episodes(
    tracking,
    plays,
    verbose=True
):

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
        ["game_id","play_id","nfl_id"]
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
            "ball_snap",
            [
                "pass_forward",
                "qb_sack",
            ]
        )

        if episode is None:
            continue

        episode["context"] = "play"
        
        episodes.append(
            episode
        )

    res = pd.concat(episodes, ignore_index=True)
    
    if verbose:
        print(res["context"].value_counts(dropna=False))

    return res


def build_te_route_episodes(
    tracking,
    plays,
    verbose=True
):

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
                "pass_arrived"
            ]
        )

        if episode is None:
            continue

        episode["role"] = "receiving"

        route = meta["route_ran"].iloc[0]

        episode["route_ran"] = route
        episode["context"] = (
            ROUTE_FAMILY.get(
                route,
                "other"
            )
        )

        episodes.append(episode)

    res = pd.concat(episodes, ignore_index=True)
    
    if verbose:
        print(res["context"].value_counts(dropna=False))

    return res


def preprocess_nfl_episodes(
    episode_df,
    feature_funcs=None,
):
    """
    NFL equivalent of preprocess().

    Output:
        one row per player-context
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
                include_groups=False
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

    return result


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
):
    print(f"Initial shape: {context_df.shape}")
    
    feature_cols = [
        c
        for c in context_df.columns
        if c not in [
            "nfl_id",
            "context",
        ]
    ]
    proc_pipe = Pipeline([("impute", tml.DfImputer(strategy="median")),
                          ('corr_filter', CorrelationFilter(threshold=0.9)),
                          ])
    res = proc_pipe.fit_transform(context_df[[c for c in context_df if c not in ["nfl_id", "context"]]])

    feature_cols = res.columns

    print(f"feature cols: {len(feature_cols)}")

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

            row[f"{feature}_min"] = vals.min()
            row[f"{feature}_mean"] = vals.mean()
            row[f"{feature}_max"] = vals.max()
            row[f"{feature}_std"] = vals.std()

        out.append(row)

    res = pd.DataFrame(out)
    res[[c for c in res if "_std" in c]] = res[[c for c in res if "_std" in c]].fillna(0)

    return res