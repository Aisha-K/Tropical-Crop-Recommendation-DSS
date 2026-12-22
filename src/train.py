
#my files
from ecocrop_rules import rank_crops
from feature import (load_yield_data_features, add_past_yield_history, PAST_YIELD_FEATURES,
                     add_shrunk_cell_mean, SHRUNK_CELL_FEATURES)

#other general
import copy
import joblib
import pandas as pd
from pathlib import Path
import numpy as np

# ML specific libraries
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, MinMaxScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression, Ridge, ElasticNet
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, StackingRegressor, VotingRegressor , AdaBoostRegressor, BaggingRegressor, GradientBoostingRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import FunctionTransformer
from sklearn.compose import make_column_transformer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import GroupKFold, KFold, LeaveOneGroupOut, train_test_split
from sklearn.base import clone
from xgboost import XGBRegressor
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DATA_DIR = PROJECT_ROOT / "data" / "model"
# Columns add_past_yield_history and add_shrunk_cell_mean need, in addition to year and yield.
PAST_YIELD_SOURCE_COLUMNS = ["district", "state", "crop_species"]
# Every column add_fold_past_yield_features adds to a fold.
FOLD_HISTORY_FEATURES = PAST_YIELD_FEATURES + SHRUNK_CELL_FEATURES


def add_full_history_features(X, y, years, past_yield_data):
    """Add past-yield history and the shrunk crop-district mean to every row of X.

    For fitting a final model on all years. Each row still uses only years
    before its own, matching what add_fold_past_yield_features gives a fold.
    """
    frame = past_yield_data.loc[X.index, PAST_YIELD_SOURCE_COLUMNS].copy()
    frame["year"] = years.loc[X.index]
    frame["yield"] = y.loc[X.index]
    history = add_past_yield_history(frame, verbose=False)
    history = add_shrunk_cell_mean(history, verbose=False)[FOLD_HISTORY_FEATURES]
    return X.join(history)


def add_fold_past_yield_features(X_train, X_validation, y_train, years, past_yield_data):
    """Add past-yield history and the shrunk crop-district mean to one temporal fold.

    Both are built only from the fold's training rows: validation-year yield
    is blanked before calculating, so no validation information reaches
    either partition.
    """
    rows = X_train.index.append(X_validation.index)
    frame = past_yield_data.loc[rows, PAST_YIELD_SOURCE_COLUMNS].copy()
    frame["year"] = years.loc[rows]
    frame["yield"] = y_train.reindex(rows)  # NaN for validation rows

    history = add_past_yield_history(frame, verbose=False)
    history = add_shrunk_cell_mean(history, verbose=False)[FOLD_HISTORY_FEATURES]
    return (
        X_train.join(history.loc[X_train.index]),
        X_validation.join(history.loc[X_validation.index]),
    )


def mean_normalized_rmse(y_true, y_pred):
    """Return RMSE divided by the mean observed target (dimensionless ratio)."""
    actual = np.asarray(y_true, dtype=float).ravel()
    mean_actual = np.nanmean(actual)
    if not np.isfinite(mean_actual) or mean_actual == 0:
        return np.nan
    return mean_squared_error(actual, np.asarray(y_pred, dtype=float).ravel()) ** 0.5 / mean_actual


def print_crop_specific_results(results, y_train, X_train):
    print(results)
    results["baseline_pred"] = predict_crop_mean_baseline(
        X_train, y_train, results[["crop_species", "state"]]
    )

    comparison = (
        results.groupby("crop_species")
        .apply(lambda g: pd.Series({
            "n_test": len(g),
            "MAE": mean_absolute_error(g["actual"], g["y_pred"]),
            "Relative_MAE": mean_absolute_error(g["actual"], g["y_pred"]) / g["actual"].mean(),
            "Baseline_MAE": mean_absolute_error(g["actual"], g["baseline_pred"]),
            "actual_median": g["actual"].median(),
            "actual_mean": g["actual"].mean()
        }), include_groups=False)
        .reset_index()
    )

    comparison["MAE_improvement_pct"] = (
        100 * (
            comparison["Baseline_MAE"] - comparison["MAE"]
        ) / comparison["Baseline_MAE"].replace(0, np.nan)
    )

    print(
        comparison
        .sort_values("MAE_improvement_pct", ascending=False)
        .to_string(index=False)
    )

def predict_crop_mean_baseline(X_train, y_train, X_test):
    """Predict each row's yield as the mean of its group in the training data.

    Uses the most specific group the inputs allow, falling back when a
    group has no training rows:
    crop-district mean (if ``district`` is given) -> crop-state mean
    (if ``state`` is given) -> crop mean -> overall training mean.
    """

    train_yields = np.asarray(y_train).ravel()
    train_data = pd.DataFrame({
        "crop_species": X_train["crop_species"].to_numpy(),
        "yield": train_yields,
    })

    # most specific grouping first
    group_levels = [
        ["crop_species", location]
        for location in ("district", "state")
        if location in X_train.columns and location in X_test.columns
    ]
    group_levels.append(["crop_species"])

    predictions = pd.Series(np.nan, index=X_test.index, dtype=float)
    for keys in group_levels:
        for column in keys[1:]:
            train_data[column] = X_train[column].to_numpy()
        group_means = train_data.groupby(keys, dropna=False)["yield"].mean()
        if len(keys) == 1:
            level_predictions = X_test[keys[0]].map(group_means).astype(float)
        else:
            test_keys = pd.MultiIndex.from_frame(X_test[keys])
            level_predictions = pd.Series(
                group_means.reindex(test_keys).to_numpy(), index=X_test.index
            )
        predictions = predictions.fillna(level_predictions)

    predictions = predictions.fillna(train_yields.mean())

    return predictions.to_numpy()

def train_crop_yield_model(X_train, X_test, y_train, y_test, model):
    """Train a crop yield prediction model and evaluate its performance."""
    
    # Train model
    if isinstance(model, CatBoostRegressor):
        has_state = "state" in X_train.columns and "state" in X_test.columns
        if has_state:
            model.fit(X_train, y_train, cat_features=["crop_species", "crop_type", "district","state"])
        else:
             model.fit(X_train, y_train, cat_features=["crop_species", "crop_type"])           
    else:
        model.fit(X_train, y_train)

    # Make predictions
    predictions = model.predict(X_test)
    predictions = np.maximum(predictions, 0) #negative yield is impossible

    # look at errors
    errors = pd.DataFrame({
    "actual": np.asarray(y_test),
    "predicted": predictions
    })

    # Print results
    #print_crop_specific_results(results, y_train, X_train)
    # Evaluate model
    mae = mean_absolute_error(y_test, predictions)
    rmse = mean_squared_error(y_test, predictions) ** 0.5
    nrmse = mean_normalized_rmse(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    # Store results
    results = {
        "model": type(model).__name__,
        "MAE": mae,
        "RMSE": rmse,
        "NRMSE": nrmse,
        "R2": r2,
        "predictions": pd.DataFrame({
            "crop_species": X_test["crop_species"].to_numpy(),
            #"state": X_test["state"].to_numpy(),
            "actual": np.asarray(y_test).ravel(),
            "y_pred": np.asarray(predictions).ravel(),
        }),
    }

    return model, results

def evaluate_feature_importance_simple(model, feature_names):
    """Evaluate and print feature importance for tree-based models."""
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        importance_df = pd.DataFrame({
            "feature": feature_names,
            "importance": importances
        }).sort_values(by="importance", ascending=False)

        print("Feature Importance:")
        print(importance_df)
    #else:
    #    print(f"Model {type(model).__name__} does not support feature importance.")


def evaluate_feature_importance(model, feature_names=None, verbose=True):
    """Extract feature importance from tree-based and linear models."""

    # Unwrap TransformedTargetRegressor, if present
    fitted_model = (
        model.regressor_
        if hasattr(model, "regressor_")
        else model
    )

    # Unwrap Pipeline, if present
    if hasattr(fitted_model, "named_steps"):
        steps = fitted_model.named_steps
        estimator = list(steps.values())[-1]

        # Get names after preprocessing (including one-hot encoding)
        preprocessor = list(steps.values())[0]

        if hasattr(preprocessor, "get_feature_names_out"):
            feature_names = preprocessor.get_feature_names_out()

    else:
        estimator = fitted_model

    # Models such as CatBoost are fitted directly on the original columns and
    # retain those names on the estimator. Fall back to the supplied inputs
    # only when the estimator does not expose names itself.
    if feature_names is None:
        feature_names = getattr(estimator, "feature_names_", None)
    if feature_names is None and hasattr(estimator, "n_features_in_"):
        feature_names = [f"feature_{i}" for i in range(estimator.n_features_in_)]

    # Tree-based models
    if hasattr(estimator, "feature_importances_"):
        importances = estimator.feature_importances_

        importance_df = pd.DataFrame({
            "feature": feature_names,
            "importance": importances
        }).sort_values("importance", ascending=False)

        # print("Feature Importance:")
        # print(importance_df)

    # Linear models
    elif hasattr(estimator, "coef_"):
        coefficients = np.asarray(estimator.coef_).flatten()

        importance_df = pd.DataFrame({
            "feature": feature_names,
            "coefficient": coefficients,
            "absolute_coefficient": np.abs(coefficients)
        }).sort_values(
            "absolute_coefficient",
            ascending=False
        )
        # Use absolute coefficient magnitude as the comparable importance
        # measure when aggregating this model across folds.
        importance_df["importance"] = importance_df["absolute_coefficient"]

        # print("Linear Model Coefficients:")
        # print(importance_df)

    else:
        if verbose:
            print("This model does not expose feature importance or coefficients.")
        return None

    # Collapse encoded columns back to their source feature. This makes the
    # result comparable across folds even when one-hot categories differ.
    if hasattr(fitted_model, "named_steps") and hasattr(preprocessor, "transformers_"):
        source_columns = []
        for _, _, columns in preprocessor.transformers_:
            if isinstance(columns, str):
                source_columns.append(columns)
            elif columns is not None:
                source_columns.extend(columns)

        def source_feature(encoded_name):
            name = str(encoded_name).split("__", 1)[-1]
            matches = [
                column for column in source_columns
                if name == column or name.startswith(f"{column}_")
            ]
            return max(matches, key=len) if matches else name

        importance_df["feature"] = importance_df["feature"].map(source_feature)
        importance_df = importance_df.groupby("feature", as_index=False).agg(
            {"importance": "sum"}
        )
        importance_df = importance_df.sort_values("importance", ascending=False)

    return importance_df


class CloneableCatBoostRegressor(CatBoostRegressor):
    def __sklearn_clone__(self):
        params = self.get_params(deep=False)
        return type(self)(
            **{k: copy.deepcopy(v) for k, v in params.items()}
        )


def create_models( cat_features_i, numerical_features, categorical_features):
    #create pipeline first
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        #("scaler", StandardScaler()), #necessary for non-tree models
        #("scaler", MinMaxScaler()), #try normalization
    ])
    preprocessor = ColumnTransformer([
        ("categorical", categorical_pipeline, categorical_features),
        ("numerical", numerical_pipeline, numerical_features),
    ])
    
    
    # 1. Linear Regression
    linear_model = make_pipeline(
        preprocessor,
        LinearRegression()
    )

    ridge_model = Pipeline([
        ('preprocessor', preprocessor),
        ('model', Ridge(
            alpha=0.1
        ))
    ])

    elastic_model = Pipeline([
        ('preprocessor', preprocessor),
        ('model', ElasticNet(
            alpha=0.1,
            l1_ratio=0.5,
            max_iter=10000
        ))
    ])

    # 2. Decision Tree
    decision_tree_model = TransformedTargetRegressor(
        regressor=Pipeline([
        ('preprocessor',preprocessor),
        ('model', DecisionTreeRegressor(
            max_depth=8,
            random_state=42
        ))
           ]),
        func=np.log1p,
        inverse_func=np.expm1
        )

    # 3. Random Forest

    random_forest_model = TransformedTargetRegressor(
        regressor=Pipeline([
            ("preprocessor", preprocessor),
            ("model", RandomForestRegressor(
                n_estimators=300,
                random_state=42,
                min_samples_leaf=3
            ))
        ]),
        # func=np.log1p,
        # inverse_func=np.expm1
    )

    # 4. Gradient Boosting
    gradient_boosting_model = TransformedTargetRegressor(
        regressor=Pipeline([
        ('preprocessor',preprocessor),
        ('model',GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=3,
            random_state=42
        ))
        ]),
        # func=np.log1p,
        # inverse_func=np.expm1
    )

    # 5. XGBoost
    xgboost_model = TransformedTargetRegressor(
        regressor=Pipeline([
        ('preprocessor', preprocessor),
        ('model', XGBRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=5,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=-1
        ))
        ]),
        # func=np.log1p,
        # inverse_func=np.expm1
    )

    # xgboost_model =  XGBRegressor(
    #         n_estimators=300,
    #         learning_rate=0.05,
    #         max_depth=5,
    #         objective="reg:squarederror",
    #         random_state=42,
    #         enable_categorical=True,
    #         n_jobs=-1
    #     )

    # 6. Catboost
    # catboost_model = TransformedTargetRegressor(
    # regressor=Pipeline([
    #     ('preprocessor', preprocessor),
    #     ('model', CatBoostRegressor(
    #         iterations=500,
    #         learning_rate=0.05,
    #         depth=6,
    #         loss_function="RMSE",
    #         verbose=0,
    #         random_seed=42#,
    #         #cat_features=("crop_species", "state","crop_type")
    #     )
    #     )]),
    #     # func=np.log1p,
    #     # inverse_func=np.expm1
    # )

    catboost_model_ensemble = CloneableCatBoostRegressor(
        iterations=500, 
        learning_rate=0.1, 
        depth=8, 
        l2_leaf_reg=3, 
        loss_function="RMSE",
        verbose=0,
        random_seed=42,
        cat_features=cat_features_i
    )

    catboost_model = CloneableCatBoostRegressor(
        iterations=500, 
        learning_rate=0.1, 
        depth=8, 
        l2_leaf_reg=3, 
        loss_function="RMSE",
        verbose=0,
        random_seed=42,
    )

    # 6. LightGBM
    lightgbm_model = TransformedTargetRegressor(
    regressor=Pipeline([
        ('preprocessor', preprocessor),
        ('model', LGBMRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            num_leaves = 31, 
            min_child_sample = 10,
            objective="regression",
            random_state=42,
            n_jobs=-1,
            verbosity=-1
        ))
        ]),
        # func=np.log1p,
        # inverse_func=np.expm1
    )

    extra_trees_model = TransformedTargetRegressor(
        regressor=Pipeline([
            ('preprocessor', preprocessor),
            ('model', ExtraTreesRegressor(
                n_estimators=100,
                max_features=0.4, 
                min_samples_leaf=4,
                min_samples_split = 6,
                random_state=42,
                n_jobs=-1
            ))
        ]),
        # func=np.log1p,
        # inverse_func=np.expm1
        transformer=StandardScaler()
    )

    knn_model = TransformedTargetRegressor(
        regressor=Pipeline([
        ('preprocessor', preprocessor),
        ('model', KNeighborsRegressor(
            n_neighbors=5,
            weights='distance',
            metric='minkowski',
            p=2
        ))
    ]),
        transformer=StandardScaler()
    )

    bagged_knn_model = TransformedTargetRegressor(
        regressor=Pipeline([
            ("preprocessor", preprocessor),
            ("model", BaggingRegressor(
                estimator=KNeighborsRegressor(
                    n_neighbors=5,
                    weights="distance",
                    metric="minkowski",
                    p=2,
                ),
                n_estimators=10,
                max_samples=0.8,
                bootstrap=True,
                n_jobs=-1,
                random_state=42,
            )),
        ]),
    )

    svm_model = TransformedTargetRegressor(
        regressor=Pipeline([
        ('preprocessor', preprocessor),
        ('model', SVR(
            kernel='rbf',
            C=10,
            epsilon=0.1,
            gamma='scale'
        ))
    ]),
        transformer=StandardScaler()

    )

    ensemble = VotingRegressor(
        estimators=[
            ("catboost_e", catboost_model_ensemble),
            ("kNN", knn_model),
            ("ETR", extra_trees_model),
        ],
        weights=[1, 1, 1],
        n_jobs=-1
    )

    ensemble_stacking = StackingRegressor(
        estimators=[
            ("catboost_e", catboost_model_ensemble),
            ("kNN", knn_model),
            ("ETR", extra_trees_model),
        ],
        final_estimator=Ridge(alpha=1.0),
        n_jobs=-1
    )

    models = { #scores for without historical yield 
        #"Ensemble": ensemble, #0.57, 
        #"Ensemble Stacking": ensemble_stacking,
        "Linear Regression": linear_model,
        #"Ridge Regression": ridge_model,
        #"Elastic Regression": elastic_model,
        # "svm": svm_model,
        #"KNN": knn_model, # 0.55, 0.53
        #"Bagged KNN": bagged_knn_model,  # 0.55, 0.53
        #"Decision Tree": decision_tree_model,
        #"Random Forest": random_forest_model,
        "Gradient Boosting": gradient_boosting_model,
        #"XGBoost": xgboost_model,
        #"LightGBM": lightgbm_model,
        #"CatBoost": catboost_model,  #0.54, 0.51
        "Extra Trees Regressor": extra_trees_model, #0.53, 
    }

    return models


def perform_5_fold_eval(models_list, X, y, kf):
    
    results_df = pd.DataFrame(columns=["Model", "MAE", "RMSE", "R2"])
    cv_folds = list(kf.split(X))
    feature_importance_results = []
    # Compute the baseline once for each fold and reuse it for every AI model.
    fold_baseline_predictions = []
    
    for train_idx, test_idx in cv_folds:
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train = y.iloc[train_idx]

        fold_baseline_predictions.append(
            predict_crop_mean_baseline(X_train, y_train, X_test)
        )

    for name, model in models_list.items():

        oof_predictions = []
        fold_feature_importances = []

        for fold, ((train_idx, test_idx), baseline_predictions) in enumerate(
            zip(cv_folds, fold_baseline_predictions), start=1
        ):

            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

            print(f"Evaluating {name}")

            model, results_1fold = train_crop_yield_model(X_train , X_test, y_train, y_test, model)
            fold_importance = evaluate_feature_importance(model, X_train.columns)
            if fold_importance is not None:
                fold_importance = fold_importance[["feature", "importance"]].copy()
                fold_importance["fold"] = fold
                fold_feature_importances.append(fold_importance)
            fold_predictions = results_1fold["predictions"].copy()
            fold_predictions["baseline_pred"] = baseline_predictions
            fold_predictions["fold"] = fold
            oof_predictions.append(fold_predictions)

            print(results_1fold["R2"])

        if fold_feature_importances:
            mean_feature_importance = (
                pd.concat(fold_feature_importances, ignore_index=True)
                .groupby("feature", as_index=False)["importance"]
                .mean()
                .sort_values("importance", ascending=False)
            )
            mean_feature_importance.insert(0, "model", name)
            feature_importance_results.append(mean_feature_importance)
            print(f"Mean feature importance across 5 folds for {name}:")
            print(mean_feature_importance.to_string(index=False))

        # Evaluate from concatenated out-of-fold predictions, with each baseline
        # prediction calculated using only that fold's training partition.
        oof_results = pd.concat(oof_predictions, ignore_index=True)
        ai_mae = mean_absolute_error(oof_results["actual"], oof_results["y_pred"])
        ai_rmse = mean_squared_error(oof_results["actual"], oof_results["y_pred"]) ** 0.5
        ai_nrmse = mean_normalized_rmse(oof_results["actual"], oof_results["y_pred"])
        ai_r2 = r2_score(oof_results["actual"], oof_results["y_pred"])
        ai_r2_std = oof_results.groupby("fold").apply(
            lambda fold_results: r2_score(
                fold_results["actual"], fold_results["y_pred"]
            )).std()
        baseline_mae = mean_absolute_error(oof_results["actual"], oof_results["baseline_pred"])
        baseline_rmse = mean_squared_error(oof_results["actual"], oof_results["baseline_pred"]) ** 0.5
        baseline_nrmse = mean_normalized_rmse(oof_results["actual"], oof_results["baseline_pred"])
        baseline_r2 = r2_score(oof_results["actual"], oof_results["baseline_pred"])
        mae_improvement = 100 * (baseline_mae - ai_mae) / baseline_mae if baseline_mae else np.nan
        rmse_improvement = 100 * (baseline_rmse - ai_rmse) / baseline_rmse if baseline_rmse else np.nan
        nrmse_improvement = 100 * (baseline_nrmse - ai_nrmse) / baseline_nrmse if baseline_nrmse else np.nan

        results_5fold = {
            "Model": name,
            "MAE": ai_mae,
            "RMSE": ai_rmse,
            "NRMSE": ai_nrmse,
            "R2": ai_r2,
            "R2_std": ai_r2_std,
            "Baseline_MAE": baseline_mae,
            "Baseline_RMSE": baseline_rmse,
            "Baseline_NRMSE": baseline_nrmse,
            "Baseline_R2": baseline_r2,
            "MAE_improvement_pct": mae_improvement,
            "RMSE_improvement_pct": rmse_improvement,
            "NRMSE_improvement_pct": nrmse_improvement,
        }

        print(f"Results for {name} (out-of-fold):")
        print(f"Model: {results_5fold['Model']}")
        print(f"MAE:  {results_5fold['MAE']:.4f}")
        print(f"RMSE: {results_5fold['RMSE']:.4f}")
        print(f"Mean-normalized RMSE: {results_5fold['NRMSE']:.4f}")
        print(f"R²: {results_5fold['R2']:.4f} ± {results_5fold['R2_std']:.4f}")
        print("Crop-mean baseline (out-of-fold):")
        print(f"MAE:  {baseline_mae:.4f}")
        print(f"RMSE: {baseline_rmse:.4f}")
        print(f"Mean-normalized RMSE: {baseline_nrmse:.4f}")
        print(f"R²:   {baseline_r2:.4f}")
        print(f"AI MAE improvement over baseline:  {mae_improvement:.2f}%")
        print(f"AI RMSE improvement over baseline: {rmse_improvement:.2f}%")
        print(f"AI NRMSE improvement over baseline: {nrmse_improvement:.2f}%")

        results_df = pd.concat([results_df, pd.DataFrame( [results_5fold]) ], ignore_index=True)

    return results_df, feature_importance_results


def print_temporal_species_results(oof_predictions, model_name, verbose=True):
    """Print per-species metrics from combined temporal out-of-fold predictions."""
    species_rows = []
    for crop_species, crop_predictions in oof_predictions.groupby(
        "crop_species", dropna=False
    ):
        actual = crop_predictions["actual"].to_numpy(dtype=float)
        predicted = crop_predictions["y_pred"].to_numpy(dtype=float)
        baseline = crop_predictions["baseline_pred"].to_numpy(dtype=float)
        mae = mean_absolute_error(actual, predicted)
        rmse = mean_squared_error(actual, predicted) ** 0.5
        baseline_mae = mean_absolute_error(actual, baseline)
        baseline_rmse = mean_squared_error(actual, baseline) ** 0.5
        r2 = (
            r2_score(actual, predicted)
            if len(actual) > 1 and np.unique(actual).size > 1
            else np.nan
        )
        baseline_r2 = (
            r2_score(actual, baseline)
            if len(actual) > 1 and np.unique(actual).size > 1
            else np.nan
        )
        species_rows.append({
            "crop_species": crop_species,
            "n_validation": len(crop_predictions),
            "validation_years": ", ".join(
                map(str, sorted(crop_predictions["validation_year"].unique()))
            ),
            "MAE": mae,
            "RMSE": rmse,
            "NRMSE": mean_normalized_rmse(actual, predicted),
            "R2": r2,
            "Baseline_MAE": baseline_mae,
            "Baseline_RMSE": baseline_rmse,
            "Baseline_NRMSE": mean_normalized_rmse(actual, baseline),
            "Baseline_R2": baseline_r2,
            "MAE_improvement_pct": (
                100 * (baseline_mae - mae) / baseline_mae if baseline_mae else np.nan
            ),
            "actual_mean": np.mean(actual),
            "actual_median": np.median(actual),
        })

    species_results = pd.DataFrame(species_rows).sort_values(
        "MAE_improvement_pct", ascending=False, na_position="last"
    )
    if verbose:
        print(f"Per-species temporal out-of-fold results for {model_name}:")
        print(species_results.to_string(index=False, float_format=lambda value: f"{value:.4f}"))

    return species_results


def perform_4fold_temporal_eval(models_list, X, y, years, save_path=None, evaluation_set="",
                                past_yield_data=None):
    """Evaluate models with four expanding-window, year-based validation folds.

    If ``past_yield_data`` is supplied (a frame indexed like ``X`` with
    district, state and crop_species), past-yield
    history and shrunk crop-district mean features are calculated within each
    fold and added to X.
    """
    temporal_folds = [
        (range(2017, 2021), 2021),
        (range(2017, 2022), 2022),
        (range(2017, 2023), 2023),
        (range(2017, 2024), 2024),
    ]
    year_values = pd.to_numeric(pd.Series(years, index=X.index), errors="coerce")
    fold_rows = []
    all_feature_importances = []

    for model_name, model in models_list.items():
        model_fold_rows = []
        model_fold_importances = []
        model_fold_predictions = []
        print(f"\n4-fold expanding-window temporal evaluation: {model_name}")

        for fold_number, (training_years, validation_year) in enumerate(temporal_folds, start=1):
            train_mask = year_values.isin(training_years)
            validation_mask = year_values.eq(validation_year)
            if not train_mask.any() or not validation_mask.any():
                raise ValueError(
                    f"Temporal fold {fold_number} needs training years "
                    f"{min(training_years)}-{max(training_years)} and validation "
                    f"year {validation_year}; one partition is empty."
                )

            X_train, X_validation = X.loc[train_mask], X.loc[validation_mask]
            y_train, y_validation = y.loc[train_mask], y.loc[validation_mask]
            if past_yield_data is not None:
                X_train, X_validation = add_fold_past_yield_features(
                    X_train, X_validation, y_train, year_values, past_yield_data
                )
            fold_model = clone(model)
            fitted_model, fold_results = train_crop_yield_model(
                X_train, X_validation, y_train, y_validation, fold_model
            )
            fold_importance = evaluate_feature_importance(
                fitted_model, X_train.columns, verbose=False
            )
            if fold_importance is not None:
                fold_importance = fold_importance[["feature", "importance"]].copy()
                fold_importance["Fold"] = fold_number
                model_fold_importances.append(fold_importance)

            predictions = fold_results["predictions"]
            baseline_predictions = predict_crop_mean_baseline(
                X_train, y_train, X_validation
            )
            fold_predictions = predictions.copy()
            fold_predictions["baseline_pred"] = baseline_predictions
            fold_predictions["Fold"] = fold_number
            fold_predictions["validation_year"] = validation_year
            model_fold_predictions.append(fold_predictions)

            baseline_mae = mean_absolute_error(y_validation, baseline_predictions)
            baseline_rmse = mean_squared_error(y_validation, baseline_predictions) ** 0.5
            model_nrmse = mean_normalized_rmse(
                predictions["actual"], predictions["y_pred"]
            )
            baseline_nrmse = mean_normalized_rmse(y_validation, baseline_predictions)
            baseline_r2 = r2_score(y_validation, baseline_predictions)
            model_mae = mean_absolute_error(predictions["actual"], predictions["y_pred"])
            model_rmse = mean_squared_error(
                predictions["actual"], predictions["y_pred"]
            ) ** 0.5
            metrics = {
                "Evaluation set": evaluation_set,
                "Model": model_name,
                "Fold": fold_number,
                "Training years": f"{min(training_years)}-{max(training_years)}",
                "Validation year": validation_year,
                "MAE": model_mae,
                "RMSE": model_rmse,
                "NRMSE": model_nrmse,
                "R2": r2_score(predictions["actual"], predictions["y_pred"]),
                "R2_std": np.nan,
                "Baseline_MAE": baseline_mae,
                "Baseline_RMSE": baseline_rmse,
                "Baseline_NRMSE": baseline_nrmse,
                "Baseline_R2": baseline_r2,
                "MAE_improvement_pct": (
                    100 * (baseline_mae - mean_absolute_error(
                        predictions["actual"], predictions["y_pred"]
                    )) / baseline_mae if baseline_mae else np.nan
                ),
                "RMSE_improvement_pct": (
                    100 * (baseline_rmse - model_rmse) / baseline_rmse
                    if baseline_rmse else np.nan
                ),
                "NRMSE_improvement_pct": (
                    100 * (baseline_nrmse - model_nrmse) / baseline_nrmse
                    if baseline_nrmse else np.nan
                ),
            }
            model_fold_rows.append(metrics)
            print(
                f"Fold {fold_number} (train {metrics['Training years']}, "
                f"validate {validation_year}): MAE={metrics['MAE']:.4f}, "
                f"RMSE={metrics['RMSE']:.4f}, R²={metrics['R2']:.4f}; "
                f"NRMSE={metrics['NRMSE']:.4f}; baseline MAE={baseline_mae:.4f}, "
                f"RMSE={baseline_rmse:.4f}, NRMSE={baseline_nrmse:.4f}, "
                f"R²={baseline_r2:.4f}"
            )

        combined_oof_predictions = pd.concat(model_fold_predictions, ignore_index=True)
        #print_temporal_species_results(combined_oof_predictions, model_name)

        fold_metrics = pd.DataFrame(model_fold_rows)
        average_row = {
            "Evaluation set": evaluation_set,
            "Model": model_name,
            "Fold": "Average across 4 folds",
            "Training years": "2017-2024 expanding window",
            "Validation year": "2021-2024",
            "MAE": fold_metrics["MAE"].mean(),
            "RMSE": fold_metrics["RMSE"].mean(),
            "NRMSE": fold_metrics["NRMSE"].mean(),
            "R2": fold_metrics["R2"].mean(),
            "R2_std": fold_metrics["R2"].std(),
            "Baseline_MAE": fold_metrics["Baseline_MAE"].mean(),
            "Baseline_RMSE": fold_metrics["Baseline_RMSE"].mean(),
            "Baseline_NRMSE": fold_metrics["Baseline_NRMSE"].mean(),
            "Baseline_R2": fold_metrics["Baseline_R2"].mean(),
            "Baseline_R2_std": fold_metrics["Baseline_R2"].std(),
            "MAE_improvement_pct": fold_metrics["MAE_improvement_pct"].mean(),
            "RMSE_improvement_pct": fold_metrics["RMSE_improvement_pct"].mean(),
            "NRMSE_improvement_pct": fold_metrics["NRMSE_improvement_pct"].mean(),
        }
        print(
            f"Average across 4 folds for {model_name}: "
            f"MAE={average_row['MAE']:.4f}, RMSE={average_row['RMSE']:.4f}, "
            f"NRMSE={average_row['NRMSE']:.4f}, "
            f"R²={average_row['R2']:.4f} ± {average_row['R2_std']:.4f}"
        )
        print(
            f"Mean baseline across 4 folds: MAE={average_row['Baseline_MAE']:.4f}, "
            f"RMSE={average_row['Baseline_RMSE']:.4f}, "
            f"NRMSE={average_row['Baseline_NRMSE']:.4f}, "
            f"R²={average_row['Baseline_R2']:.4f} ± "
            f"{average_row['Baseline_R2_std']:.4f}; "
            f"AI improvement: MAE={average_row['MAE_improvement_pct']:.2f}%, "
            f"RMSE={average_row['RMSE_improvement_pct']:.2f}%, "
            f"NRMSE={average_row['NRMSE_improvement_pct']:.2f}%"
        )
        fold_rows.extend(model_fold_rows)
        fold_rows.append(average_row)

        if model_fold_importances:
            mean_importance = (
                pd.concat(model_fold_importances, ignore_index=True)
                .groupby("feature", as_index=False)["importance"]
                .mean()
                .sort_values("importance", ascending=False)
            )
            mean_importance.insert(0, "Model", model_name)
            mean_importance.insert(0, "Evaluation set", evaluation_set)
            all_feature_importances.append(mean_importance)
            print(f"Mean feature importance across 4 temporal folds for {model_name}:")
            print(mean_importance.to_string(index=False))

    results = pd.DataFrame(fold_rows)
    feature_importances = (
        pd.concat(all_feature_importances, ignore_index=True)
        if all_feature_importances
        else pd.DataFrame(columns=["Evaluation set", "Model", "feature", "importance"])
    )
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        results.to_csv(save_path, index=False)
    return results, feature_importances


def perform_grouped_eval(models_list, X, y, districts, states, save_path=None, evaluation_set=""):
    """Evaluate models on districts, then states, that are absent from training.

    Two splits are run: 5-fold with whole districts held out, and
    leave-one-state-out. ``districts`` and ``states`` only define the folds and
    are not model features. Metrics are pooled over all held-out predictions;
    R2_std is the spread of R2 across folds.
    """
    grouped_splits = {
        "Unseen districts (5-fold)": list(
            GroupKFold(n_splits=5, shuffle=True, random_state=42).split(X, y, districts)
        ),
        "Unseen states (leave-one-out)": list(LeaveOneGroupOut().split(X, y, states)),
    }
    rows = []

    for split_name, folds in grouped_splits.items():
        # the baseline does not depend on the model, so compute it once per fold
        baselines = [
            predict_crop_mean_baseline(X.iloc[train_idx], y.iloc[train_idx], X.iloc[test_idx])
            for train_idx, test_idx in folds
        ]

        for model_name, model in models_list.items():
            fold_predictions = []
            for fold, ((train_idx, test_idx), baseline) in enumerate(zip(folds, baselines), start=1):
                _, fold_results = train_crop_yield_model(
                    X.iloc[train_idx], X.iloc[test_idx],
                    y.iloc[train_idx], y.iloc[test_idx], clone(model)
                )
                fold_predictions.append(
                    fold_results["predictions"].assign(baseline_pred=baseline, fold=fold)
                )

            oof = pd.concat(fold_predictions, ignore_index=True)
            fold_r2 = [r2_score(f["actual"], f["y_pred"]) for _, f in oof.groupby("fold")]
            mae = mean_absolute_error(oof["actual"], oof["y_pred"])
            baseline_mae = mean_absolute_error(oof["actual"], oof["baseline_pred"])
            row = {
                "Evaluation set": evaluation_set,
                "Split": split_name,
                "Model": model_name,
                "Folds": len(folds),
                "MAE": mae,
                "RMSE": mean_squared_error(oof["actual"], oof["y_pred"]) ** 0.5,
                "NRMSE": mean_normalized_rmse(oof["actual"], oof["y_pred"]),
                "R2": r2_score(oof["actual"], oof["y_pred"]),
                "R2_std": np.std(fold_r2, ddof=1),
                "Baseline_MAE": baseline_mae,
                "Baseline_RMSE": mean_squared_error(oof["actual"], oof["baseline_pred"]) ** 0.5,
                "Baseline_NRMSE": mean_normalized_rmse(oof["actual"], oof["baseline_pred"]),
                "Baseline_R2": r2_score(oof["actual"], oof["baseline_pred"]),
                "MAE_improvement_pct": 100 * (baseline_mae - mae) / baseline_mae,
            }
            rows.append(row)
            print(
                f"{split_name}, {model_name}: MAE={row['MAE']:.4f}, RMSE={row['RMSE']:.4f}, "
                f"R²={row['R2']:.4f} ± {row['R2_std']:.4f}; "
                f"baseline MAE={baseline_mae:.4f}, R²={row['Baseline_R2']:.4f}"
            )

    results = pd.DataFrame(rows)
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        results.to_csv(save_path, index=False)
        print(f"Saved grouped evaluation results to {save_path}")
    return results


def test_models( X, y, model_name ,
        categorical_features, numerical_features,
        results_df, feature_importance, temporal_results, temporal_feature_importances,
        past_yield_data=None):

    years = X["year"].copy()
    X = X.drop(columns=["year"])

    # Past-yield and shrunk-mean features are added per fold, so the models must expect them.
    if past_yield_data is not None:
        numerical_features = numerical_features + FOLD_HISTORY_FEATURES

    cat_feature_indices = [
        X.columns.get_loc(col)
        for col in categorical_features
    ]

    #create models
    models_list = create_models( cat_feature_indices, 
                                numerical_features, 
                                categorical_features)

    #train and evaluate models
    # Five-fold validation is temporarily disabled; use temporal evaluation below.
    # kf = KFold(
    #     n_splits=5,
    #     shuffle=True,
    #     random_state=42
    # )
    # fivefold_results, fivefold_importance = perform_5_fold_eval(models_list, X, y, kf)
    # fivefold_results.insert(0, "Evaluation set", model_name)
    # results_df.extend(fivefold_results.to_dict("records"))
    # for importance_df in fivefold_importance:
    #     importance_df.insert(0, "Evaluation set", model_name)
    #     feature_importance.extend(importance_df.to_dict("records"))

    # Temporal evaluation
    temporal_metrics, temporal_importance = perform_4fold_temporal_eval(
        models_list, X, y, years, evaluation_set=model_name,
        past_yield_data=past_yield_data,
    )
    temporal_results.append(temporal_metrics)
    temporal_feature_importances.append(temporal_importance)
    
    return results_df, feature_importance, temporal_results, temporal_feature_importances


def main() -> None:
    results_df = []
    feature_importance = []
    temporal_results = []
    temporal_feature_importances = []

    # get features and target data
    X_orig, y = load_yield_data_features()

    # optional past-yield history features, calculated inside each temporal fold
    past_yield_data = X_orig[PAST_YIELD_SOURCE_COLUMNS]

    #----------------------------------- first model: simple Malaysian (MY)
    # features
    print("First model: Malaysian model")
    categorical_features = [ "crop_species", "crop_type", "district","state"]
    numerical_features = []

    #limit columns in X to only those in categorical_features and numerical_features
    X = X_orig[categorical_features + numerical_features + ['year']]

    results_df, feature_importance, temporal_results, temporal_feature_importances = test_models(X, y, "Malaysian model",categorical_features, numerical_features,
                results_df, feature_importance, temporal_results, temporal_feature_importances,
                past_yield_data=past_yield_data
                )



    # final model uses the same history features as the evaluation;
    # predict.py builds them for the year after the last one in the data
    X = add_full_history_features(X.drop(columns=["year"]), y, X_orig["year"], past_yield_data)
    #save final models (ensemble for geo model)
    model = create_models([], numerical_features + FOLD_HISTORY_FEATURES, categorical_features)["Extra Trees Regressor"]
    model = model.fit(X, y)
    joblib.dump(model, MODEL_DATA_DIR / f"final_MY.pkl")
    print("Model saved: Final_MY.pkl")
    
    #----------------------------------- second model: advanced, general model
    print("Second model: Adv general model") 
    
    # features
    categorical_features = [ "crop_species", "crop_type"]
    numerical_features = [
        # 'temperature_range',
        # 'avg_temp_max',
        # 'avg_temp_min',
        # "diff_from_maxtmp",
        # "diff_from_mintmp",
        # "diff_from_min_rain",
        # "diff_from_max_rain",
        # "rainfall_mean",
        # 'et0_fao_evapotranspiration',
        # 'shortwave_radiation_sum',
        # "rain_days",
        # "heavy_rain_days",
        # "xtrm_rain_days",
        "latitude",
        "longitude",
        "ph_diff", 
        "pH",
        "soc",
        "cec",
        "nitrogen",
        "clay",
        # "soc_bin",
        # "cec_bin",
        # "nitrogen_bin",
        # "clay_bin",
    ]

    X = X_orig[categorical_features + numerical_features + ['year'] ]
   
    # results_df, feature_importance, temporal_results, temporal_feature_importances = test_models(X, y, "Advanced model",categorical_features, numerical_features,
    #             results_df, feature_importance, temporal_results, temporal_feature_importances,
    #             #past_yield_data=past_yield_data
    #             )

    # advanced model only: test on districts and states it was not trained on
    X_grouped = X.drop(columns=["year"])
    perform_grouped_eval(
        create_models(
            [X_grouped.columns.get_loc(col) for col in categorical_features],
            numerical_features, categorical_features
        ),
        X_grouped, y, districts=X_orig["district"], states=X_orig["state"],
        save_path=MODEL_DATA_DIR / "grouped_eval_advanced.csv",
        evaluation_set="Advanced model",
    )


    # model for soil + weather vars only
    model = create_models([], numerical_features, categorical_features)["Extra Trees Regressor"]

    X = X.drop(columns=["year"])
    model = model.fit(X, y)
    joblib.dump(model, MODEL_DATA_DIR / f"final_adv.pkl")
    print("Model saved: Final_adv.pkl")

    #----------------------------------- third model, advanced MY model
    # print("Third model: Advanced Malaysian model")

    # # features
    # categorical_features = [ "crop_species", "crop_type", "district","state"]
    # numerical_features = [
    #     'temperature_range',
    #     'avg_temp_max',
    #     'avg_temp_min',
    #     "diff_from_maxtmp",
    #     "diff_from_mintmp",
    #     "rain_mean",
    #     'et0_fao_evapotranspiration',
    #     'shortwave_radiation_sum',
    #     "ph_diff", 
    #     "pH",
    #     "soc",
    #     "cec",
    #     "nitrogen",
    #     "clay",
    # ]

    # #limit columns in X to only those in categorical_features and numerical_features
    # X = X_orig[categorical_features + numerical_features + ['year']]

    # results_df, feature_importance, temporal_results, temporal_feature_importances = test_models(X, y, "Advanced MY model",categorical_features, numerical_features, 
    #             results_df, feature_importance, temporal_results, temporal_feature_importances)


    # #save final best model
    # model = CatBoostRegressor(
    #     iterations=500, 
    #     learning_rate=0.05, 
    #     depth=8, 
    #     #l2_leaf_reg=5, 
    #     loss_function="RMSE",
    #     verbose=0,
    #     random_seed=42,
    #     cat_features=categorical_features
    # )

    # X = X.drop(columns=["year"])
    # model = model.fit(X, y)
    # joblib.dump(model, MODEL_DATA_DIR / f"final_MY_adv.pkl")


    #----------------------------------- output results

    # Five-fold result saving is disabled along with the five-fold evaluation.
    # results_path = MODEL_DATA_DIR / "eval_5fold.csv"
    # results_path.parent.mkdir(parents=True, exist_ok=True)
    # pd.DataFrame(results_df).to_csv(results_path, index=False)
    # print(f"Saved five-fold evaluation results to {results_path}")
    # if feature_importance:
    #     feature_importance_df = pd.DataFrame(feature_importance)
    #     feature_importance_df["importance"] = feature_importance_df["importance"].round(2)
    #     feature_importance_path = MODEL_DATA_DIR / "feature_importance_5fold.csv"
    #     feature_importance_df.to_csv(feature_importance_path, index=False)
    #     print(f"Saved five-fold feature importances to {feature_importance_path}")

    # output accumalated temporal files
    temporal_results_path = PROJECT_ROOT / "data"/ "model" / "temporal_eval_4fold.csv"
    temporal_results_path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(temporal_results, ignore_index=True).to_csv(
        temporal_results_path, index=False
    )
    print(f"Saved four-fold temporal evaluation results to {temporal_results_path}")

    temporal_importance_path = PROJECT_ROOT/ "data" / "model" / "temporal_feature_importance_4fold.csv"
    combined_importances = pd.concat(temporal_feature_importances, ignore_index=True)
    combined_importances["importance"] = combined_importances["importance"].round(6)
    combined_importances.to_csv(temporal_importance_path, index=False)
    print(f"Saved temporal feature importances to {temporal_importance_path}")

if __name__ == "__main__":
    main()
