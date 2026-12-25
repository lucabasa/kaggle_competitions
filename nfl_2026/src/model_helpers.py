import pandas as pd
import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import cross_val_score, GroupKFold, KFold
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline

import lightgbm as lgb

import statsmodels.api as sm

import copy

import tubesml as tml

from src.cv_score import GroupCrossValidate

from functools import partial

import optuna
from optuna.samplers import TPESampler


def fit_trait_transfer_model(
        df,
        target,
        combine_traits,
        season_col="season",
        exposure_col="count_nfl",
        id_col="nfl_id",
        exposure_weight="log",
        alphas=None,
        cv=5
):

    cols = copy.deepcopy(combine_traits)
    cols += [target]

    if season_col:
        cols += [season_col]

    if exposure_col:
        cols += [exposure_col]

    if id_col:
        cols += [id_col]

    data = (
        df[cols]
        .dropna()
        .copy()
        .reset_index(drop=True)
    )

    if exposure_col:

        exposure_filter = (
            data[exposure_col]
            .quantile(0.1)
        )

        data = data[
            data[exposure_col]
            > exposure_filter
        ]

        data["log_exposure"] = np.log1p(
            data[exposure_col]
        )

    if alphas is None:
        alphas = np.logspace(
            -3,
            3,
            100
        )

    if exposure_col:

        if exposure_weight == "sqrt":

            weights = np.sqrt(
                data[exposure_col]
            )

        elif exposure_weight == "log":

            weights = np.log1p(
                data[exposure_col]
            )

        else:

            weights = np.ones(
                len(data)
            )

    else:

        weights = np.ones(
            len(data)
        )

    predictors = copy.deepcopy(
        combine_traits
    )

    if season_col:
        predictors += [season_col]

    if exposure_col:
        predictors += [
            "log_exposure"
        ]

    y = data[target]

    # -----------------------------------
    # WLS
    # -----------------------------------

    X = sm.add_constant(
        data[predictors]
    )

    wls = sm.WLS(
        y.astype(float),
        X.astype(float),
        weights=weights
    ).fit()

    ols_summary = pd.DataFrame(
        {
            "coef": wls.params,
            "p_value": wls.pvalues,
            "ci_lower":
                wls.conf_int()[0],
            "ci_upper":
                wls.conf_int()[1]
        }
    )

    # -----------------------------------
    # ML data
    # -----------------------------------

    forest_cols = copy.deepcopy(
        combine_traits
    )

    if season_col:
        forest_cols += [season_col]
    
    scaler = StandardScaler()

    X_ridge = scaler.fit_transform(
        data[forest_cols]
    )

    # -----------------------------------
    # Group CV
    # -----------------------------------

    if (
        id_col is not None
        and id_col in data.columns
    ):

        groups = data[id_col]

        kfold = GroupKFold(
            n_splits=cv
        )

    else:
        print("No Groups found")
        groups = None

        kfold = KFold(
            n_splits=cv,
            shuffle=True,
            random_state=34
        )

    # -----------------------------------
    # Ridge
    # -----------------------------------

    ridge = RidgeCV(
        alphas=alphas,
        cv=cv
    )

    ridge.fit(
        X_ridge,
        y
    )

    cv_scores = cross_val_score(
        ridge,
        X_ridge,
        y,
        cv=kfold,
        groups=groups,
        scoring="r2"
    )

    ridge_summary = pd.DataFrame(
        {
            "feature": forest_cols,
            "ridge_coef":
                ridge.coef_
        }
    )

    ridge_summary = (
        ridge_summary
        .sort_values(
            "ridge_coef",
            key=np.abs,
            ascending=False
        )
    )

    # -----------------------------------
    # Random Forest
    # -----------------------------------

    if id_col:
        forest_cols += [id_col]

    forest = RandomForestRegressor(
        n_estimators=500,
        max_depth=5,
        min_samples_leaf=10,
        random_state=45,
        n_jobs=-1
    )

    forest_score = GroupCrossValidate(
        data=data[forest_cols],
        target=y,
        estimator=forest,
        cv=kfold,
        groups=id_col,
        imp_coef=True,
        shap=True,
        check_shap_additivity=False
    )

    oof, result_dict = (
        forest_score.score()
    )

    r2_forest = r2_score(
        y_true=y,
        y_pred=oof
    )

    # -----------------------------------
    # LightGBM
    # -----------------------------------

    lgb_model = (
        lgb.LGBMRegressor(
            n_estimators=500,
            learning_rate=0.03,
            max_depth=3,
            num_leaves=7,
            min_child_samples=15,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=1,
            reg_lambda=1,
            random_state=343,
            n_jobs=-1,
            verbose=-1
        )
    )

    callbacks = [
        lgb.early_stopping(
            100,
            verbose=0
        )
    ]

    fit_params_lgb = {
        "callbacks": callbacks,
        "eval_metric": "r2"
    }

    lgb_score = (
        GroupCrossValidate(
            data=data[forest_cols],
            target=y.astype(float),
            estimator=lgb_model,
            cv=kfold,
            groups=id_col,
            imp_coef=True,
            shap=True,
            early_stopping=True,
            fit_params=fit_params_lgb,
            check_shap_additivity=False
        )
    )

    oof_lgb, result_dict_lgb = (
        lgb_score.score()
    )

    r2_lgb = r2_score(
        y_true=y,
        y_pred=oof_lgb
    )

    print(
        f"Data points: {len(data)}"
    )

    print(
        f"WLS r2: {wls.rsquared} "
        f"Adj: {wls.rsquared_adj}"
    )

    print(
        f"Ridge alpha: {ridge.alpha_}, "
        f"CV: {round(cv_scores.mean(),4)} "
        f"+- {round(cv_scores.std(),4)}"
    )

    print(
        f"Forest: {r2_forest}"
    )

    print(
        f"LGBM: {r2_lgb}, "
        f"iterations: "
        f"{result_dict_lgb['iterations']}"
    )

    return {
        "n": len(data),
        "target": target,
        "r2": wls.rsquared,
        "adj_r2": wls.rsquared_adj,
        "ridge_alpha": ridge.alpha_,
        "cv_r2_mean": cv_scores.mean(),
        "cv_r2_std": cv_scores.std(),
        "coefficients": ols_summary,
        "ridge_coefficients":
            ridge_summary,
        "wls_model": wls,
        "ridge_model": ridge,
        "forest_r2": r2_forest,
        "forest_imp":
            result_dict["feat_imp"],
        "lgb_r2": r2_lgb,
        "lgb_imp":
            result_dict_lgb["feat_imp"],
        "forest_shap":
            result_dict["shap_values"],
        "lgb_shap":
            result_dict_lgb["shap_values"]
    }


def fit_all_traits(df, combine_traits, nfl_traits, exposure_column, season_column, id_column="nfl_id"):
    results = {}

    for trait in nfl_traits:
        print(trait)

        res = fit_trait_transfer_model(df=df, combine_traits=combine_traits, target=trait,
                                       exposure_col=exposure_column, season_col=season_column, id_col=id_column)

        results[trait] = res

    return results


def compare_predictor_sets(data, combine_results, predictors_dict, nfl_traits, tune=False, params_dict=None):
    tmp = data.copy()
    tmp = pd.merge(tmp, combine_results.drop(["combine_position", "draft_year"], axis=1), on="nfl_id", how="left")
    tmp = tmp[tmp["season"] == 1]
    
    res_total = {}

    for pred_name, predictors in predictors_dict.items():
        print(pred_name)

        res = {}

        for trait in nfl_traits:
            if tune:
                bp = tune_lgb(tmp[predictors], tmp[trait])
                print(trait, bp)
                lgb_model = lgb.LGBMRegressor(n_estimators=1000,
                        learning_rate=0.03,
                        subsample_freq=1,
                        random_state=343,
                        n_jobs=-1,
                        verbose=-1,
                        **bp)
            else:
                if params_dict is None:
                    lgb_model = (
                            lgb.LGBMRegressor(
                                n_estimators=1000,
                                learning_rate=0.03,
                                max_depth=3,
                                num_leaves=7,
                                min_child_samples=15,
                                subsample=0.8,
                                subsample_freq=1,
                                colsample_bytree=0.8,
                                reg_alpha=1,
                                reg_lambda=1,
                                random_state=343,
                                n_jobs=-1,
                                verbose=-1
                            )
                        )
                else:
                    lgb_model = (
                        lgb.LGBMRegressor(
                            n_estimators=1000,
                            learning_rate=0.03,
                            subsample_freq=1,
                            random_state=343,
                            n_jobs=-1,
                            verbose=-1,
                            **params_dict[pred_name][trait]
                        )
                    )
            
            callbacks = [
                lgb.early_stopping(
                    100,
                    verbose=0
                )
            ]

            fit_params_lgb = {
                "callbacks": callbacks,
                "eval_metric": "r2"
            }

            pipe = Pipeline([("imputer", tml.DfImputer(strategy="median")), ("model", lgb_model)])
            kfold = KFold(
                        n_splits=7,
                        shuffle=True,
                        random_state=34
                    )
            lgb_score = (
                    tml.CrossValidate(
                        data=tmp[predictors],
                        target=tmp[trait],
                        estimator=pipe,
                        cv=kfold,
                        imp_coef=True,
                        shap=True,
                        early_stopping=True,
                        fit_params=fit_params_lgb,
                        check_shap_additivity=False
                    )
                )
            oof_lgb, result_dict_lgb = (
                    lgb_score.score()
                )

            r2_lgb = r2_score(
                    y_true=tmp[trait],
                    y_pred=oof_lgb
                )

            if tune:
                lgb_model = (
                            lgb.LGBMRegressor(
                                n_estimators=1000,
                                learning_rate=0.03,
                                max_depth=3,
                                num_leaves=7,
                                min_child_samples=15,
                                subsample=0.8,
                                subsample_freq=1,
                                colsample_bytree=0.8,
                                reg_alpha=1,
                                reg_lambda=1,
                                random_state=343,
                                n_jobs=-1,
                                verbose=-1
                            )
                        )
                pipe = Pipeline([("imputer", tml.DfImputer(strategy="median")), ("model", lgb_model)])
                lgb_score = (
                                    tml.CrossValidate(
                                        data=tmp[predictors],
                                        target=tmp[trait],
                                        estimator=pipe,
                                        cv=kfold,
                                        imp_coef=True,
                                        shap=True,
                                        early_stopping=True,
                                        fit_params=fit_params_lgb,
                                        check_shap_additivity=False
                                    )
                                )
                oof_lgb_orig, result_dict_lgb_orig = (
                                    lgb_score.score()
                                )
                r2_lgb_orig = r2_score(
                                    y_true=tmp[trait],
                                    y_pred=oof_lgb_orig
                                )

                print(f"Tuned r2 vs Untuned: {r2_lgb} - {r2_lgb_orig}")
                if r2_lgb_orig > r2_lgb:
                    print("Tuning failed")
                    r2_lgb = r2_lgb_orig
                    result_dict_lgb = result_dict_lgb_orig
                    params = {"max_depth": 3,
                              "num_leaves": 7,
                              "reg_lambda": 1,
                              "reg_alpha": 1,
                              "colsample_bytree": 0.8,
                              "subsample": 0.8,
                              "min_child_samples": 15}
                else:
                    params = bp

            else:
                params = {"max_depth": 3,
                          "num_leaves": 7,
                          "reg_lambda": 1,
                          "reg_alpha": 1,
                          "colsample_bytree": 0.8,
                          "subsample": 0.8,
                          "min_child_samples": 15}


            res[trait] = {"n": len(tmp), "r2": r2_lgb,
                                "iterations": result_dict_lgb['iterations'],
                                "lgb_shap": result_dict_lgb["shap_values"], 
                                "lgb_imp": result_dict_lgb["feat_imp"],
                                "params": params}

        res_total[pred_name] = res

        for trait in nfl_traits:
            print(trait, res[trait]["n"], res[trait]["r2"], res[trait]["iterations"])


    best_predictors = []
    for predictor_name in res_total.keys():
        for trait_name in res_total[predictor_name].keys():
            r2_value = res_total[predictor_name][trait_name]["r2"]
            best_predictors.append({
                'predictor_name': predictor_name,
                'trait_name': trait_name,
                'r2': r2_value
            })

    df = pd.DataFrame(best_predictors)

    # Find the predictor with highest r2 for each trait
    best_predictors = df.loc[df.groupby('trait_name')['r2'].idxmax()][['trait_name', 'predictor_name']].set_index('trait_name')['predictor_name'].to_dict()

    res_total["data_to_plot"] = {}

    for trait in nfl_traits:
        if res_total[best_predictors[trait]][trait]["r2"] > 0:
            print(trait, best_predictors[trait], res_total[best_predictors[trait]][trait]["r2"])
            tml.plot_feat_imp(res_total[best_predictors[trait]][trait]["lgb_imp"], imp="both", n=20)
            to_plot = res_total[best_predictors[trait]][trait]["lgb_imp"].head(4)["Feature"].to_list()
            tml.plot_shap_values(res_total[best_predictors[trait]][trait]["lgb_shap"], features=to_plot)
            shap_split = get_shap_split(res_total[best_predictors[trait]][trait]["lgb_imp"], predictors_dict)
            res_total[best_predictors[trait]][trait]["shap_split"] = shap_split
            print(shap_split)
            res_total["data_to_plot"][trait] = shap_split

    return res_total


def tune_lgb(data, target):
    sampler = TPESampler(seed=645)  # Make the sampler behave in a deterministic way.
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction='maximize', sampler=sampler)

    objective_with_data = partial(objective, data=data, target=target)

    study.optimize(objective_with_data, n_trials=500, n_jobs=-1, show_progress_bar=True)

    return study.best_trial.params


def objective(trial, data, target):
    param = {
        "max_depth": trial.suggest_int("max_depth", 1, 40),
        "num_leaves": trial.suggest_int("num_leaves", 5, 60),
        "reg_lambda": trial.suggest_float("reg_lambda", 0, 100.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 0, 100.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1),
        "subsample": trial.suggest_float("subsample", 0.4, 1),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 200)
    }

    DROP = ["id", "class", "target"]
    
    train = data[[c for c in data if c not in DROP]].copy()

    kfold = KFold(
            n_splits=7,
            shuffle=True,
            random_state=3465 # different splits to avoid optimizing on the same folds
        )

    
    full_pipe = Pipeline([("imputer", tml.DfImputer(strategy="median")), 
                        ("model", lgb.LGBMRegressor(n_estimators=1000,
                                                learning_rate=0.03,
                                                max_depth=param['max_depth'],
                                                num_leaves=param["num_leaves"],
                                                min_child_samples=param["min_child_samples"],
                                                subsample=param['subsample'],
                                                subsample_freq=1,
                                                colsample_bytree=param["colsample_bytree"],
                                                reg_alpha=param['reg_alpha'],
                                                reg_lambda=param['reg_lambda'],
                                                random_state=343,
                                                verbose=-1))])

    callbacks = [lgb.early_stopping(100, verbose=0)]
    fit_params = {"callbacks":callbacks, "eval_metric": "r2"}

    cvscore = tml.CrossValidate(data=train, target=target, cv=kfold, estimator=full_pipe, fit_params=fit_params,
                                early_stopping=True)
    oof, _ = cvscore.score()

    score = r2_score(y_true=target, y_pred=oof)
    
    return score

def get_shap_split(feat_imp, predictors_dict):
    dict_to_use = {key: value for key, value in predictors_dict.items() if key in ["draft", "basic", "combine", "nfl"]}
    feat_tmp = feat_imp.copy()
    feature_set = []
    for feature in feat_tmp['Feature']:
        found = False
        for set_name, string_list in dict_to_use.items():
            if feature in string_list:
                feature_set.append(set_name)
                found = True
                break
        if not found:
            feature_set.append(None)  # or 'unknown' or some default value

    feat_tmp["feature_set"] = feature_set

    res = feat_tmp.groupby("feature_set")[["shap_importance"]].sum().reset_index()
    total_shap = res["shap_importance"].sum()
    res["relative_importance"] = res["shap_importance"] / total_shap

    return res