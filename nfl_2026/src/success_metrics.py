import pandas as pd
import numpy as np


def build_success_metrics(
    plays_df,
    career_df,
    first_year=True,
):
    """
    Returns:
        dict[
            role -> DataFrame
        ]

    Roles:
        WR
        TE
        OL
        DL
        DB
    """

    plays = plays_df.copy()

    if first_year:
        plays = plays[
            (plays["season_n"] == 1)
            & (plays["season_type"] == "REG")
        ]

    awards = career_df.set_index("nfl_id")[
        [
            "ap_all_pro_1st_team",
            "ap_all_pro_2nd_team",
            "pro_bowl_original_ballot",
            "tot_awards",
        ]
    ]

    awards["achievement_score"] = (
        2 * awards["ap_all_pro_1st_team"].fillna(0)
        + awards["ap_all_pro_2nd_team"].fillna(0)
        + 0.5 * awards["pro_bowl_original_ballot"].fillna(0)
    )

    draft_pick = np.log(
        career_df
        .set_index("nfl_id")["draft_overall_pick"]
        .fillna(9999)
    )

    out = {}

    # =====================================================
    # WR
    # =====================================================

    wr = plays[
        plays["combine_position"] == "WR"
    ].copy()

    if len(wr):

        route_avg = (
            wr.groupby("route_ran")[
                "separation_at_pass_forward"
            ]
            .transform("mean")
        )

        wr["sep_oe"] = (
            wr["separation_at_pass_forward"]
            - route_avg
        )

        wr["yac_oe"] = (
            wr["yards_after_catch"]
            - wr["expected_yards_after_catch"]
        )

        wr_metrics = pd.DataFrame({

            "wr_playing_time":
                wr.groupby("nfl_id").size(),

            "wr_target_earning_score":
                wr.groupby("nfl_id")["target"].mean(),

            "wr_separation_score":
                wr.groupby("nfl_id")["sep_oe"].mean(),

            "wr_yac_creation_score":
                wr.groupby("nfl_id")["yac_oe"].mean(),

        })

        wr_metrics = (
            wr_metrics
            .join(awards["achievement_score"])
            .join(draft_pick)
        )

        out["WR"] = wr_metrics.reset_index()

    # =====================================================
    # TE
    # =====================================================

    te = plays[
        plays["combine_position"] == "TE"
    ].copy()

    if len(te):

        te_metrics = pd.DataFrame({

            "te_playing_time":
                te.groupby("nfl_id").size(),

            "te_receiving_impact":
                te.groupby("nfl_id")["target"].mean(),

            "te_separation_score":
                te.groupby("nfl_id")[
                    "separation_at_pass_forward"
                ].mean(),

            "te_pass_protection_score":
                1 - te.groupby("nfl_id")[
                    "pressure_allowed"
                ].mean(),

        })

        te_metrics = (
            te_metrics
            .join(awards["achievement_score"])
            .join(draft_pick)
        )

        out["TE"] = te_metrics.reset_index()

    # =====================================================
    # OL
    # =====================================================

    ol = plays[
        plays["combine_position"]
        .isin(["OT", "OG", "C", "OL"])
    ].copy()

    if len(ol):

        pressures = (
            ol.groupby("nfl_id")[
                "pressure_allowed"
            ].sum()
        )

        rushers = (
            ol.groupby("nfl_id")[
                "pass_rushers_encountered"
            ].sum()
        )

        pressure_rate = pressures.div(
            rushers.replace(0, np.nan)
        )

        ol_metrics = pd.DataFrame({

            "ol_playing_time":
                ol.groupby("nfl_id").size(),

            "ol_pass_protection_score":
                1 - pressure_rate,

            "ol_sack_prevention_score":
                1 - ol.groupby("nfl_id")[
                    "sack_allowed"
                ].mean(),

            "ol_pressure_resistance":
                ol.groupby("nfl_id")[
                    "time_to_pressure_allowed"
                ].mean(),

        })

        ol_metrics = (
            ol_metrics
            .join(awards["achievement_score"])
            .join(draft_pick)
        )

        out["OL"] = ol_metrics.reset_index()

    # =====================================================
    # DL
    # =====================================================

    dl = plays[
        plays["combine_position"]
        .isin(["DE", "DT", "DL"])
    ].copy()

    if len(dl):

        dl_metrics = pd.DataFrame({

            "dl_playing_time":
                dl.groupby("nfl_id").size(),

            "dl_pressure_generation":
                dl.groupby("nfl_id")[
                    "time_to_pressure"
                ].apply(
                    lambda x: x.notna().mean()
                ),

            "dl_get_off_score":
                dl.groupby("nfl_id")[
                    "player_get_off"
                ].mean(),

            "dl_disruption_score":
                (
                    dl["sack"].fillna(0)
                    + dl["tackle_for_loss"].fillna(0)
                    + dl["caused_forced_fumble"].fillna(0)
                )
                .groupby(dl["nfl_id"])
                .mean(),

        })

        dl_metrics = (
            dl_metrics
            .join(awards["achievement_score"])
            .join(draft_pick)
        )

        out["DL"] = dl_metrics.reset_index()

    # =====================================================
    # DB
    # =====================================================

    db = plays[
        plays["combine_position"]
        .isin(["CB", "S", "DB"])
    ].copy()

    if len(db):

        db_metrics = pd.DataFrame({

            "db_playing_time":
                db.groupby("nfl_id").size(),

            "db_playmaking_score":
                (
                    db["caused_forced_fumble"].fillna(0)
                    + db["recovered_fumble"].fillna(0)
                    + db["tackle_for_loss"].fillna(0)
                )
                .groupby(db["nfl_id"])
                .mean(),

            "db_tackling_reliability":
                (
                    db["tackle"].fillna(0)
                    + db["assist"].fillna(0)
                )
                .groupby(db["nfl_id"])
                .mean(),

        })

        db_metrics = (
            db_metrics
            .join(awards["achievement_score"])
            .join(draft_pick)
        )

        out["DB"] = db_metrics.reset_index()

    return out