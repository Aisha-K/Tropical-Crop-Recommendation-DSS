from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR

from ecocrop_rules import rank_crops
from feature import load_yield_data_features
import joblib
import pandas as pd
from pathlib import Path
import numpy as np

# ML specific libraries
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, VotingRegressor , AdaBoostRegressor, GradientBoostingRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import FunctionTransformer
from sklearn.compose import make_column_transformer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import KFold, train_test_split

from xgboost import XGBRegressor
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DATA_DIR = PROJECT_ROOT / "data" / "model"


def test_ecocrop_ranking(ecocrop_df):
    farmer_inputs = {
        "mean_min_temp_c": 23.0,
        "mean_max_temp_c": 32.0,
        "annual_rainfall_mm": 2400,
        "soil_ph": 5.8,
        "fertility": None,
        "salinity": None,
    }

    ranked_crops = rank_crops(
        ecocrop_df=ecocrop_df,
        inputs=farmer_inputs,
    )

    print(
        ranked_crops[
            [
                "rank",
                "crop_name",
                "scientific_name",
                "overall_score",
                "temperature_score",
                "rainfall_score",
                "ph_score",
                "status",
                "limiting_factors",
            ]
        ].head(20)
    )
        
    farmer_inputs = {
        "mean_min_temp_c": 23.0,
        "mean_max_temp_c": 32.0,
        "annual_rainfall_mm": 2400,
        "soil_ph": 5.8,
        "fertility": None,
        "salinity": None,
    }

    ranked_crops = rank_crops(
        ecocrop_df=ecocrop_df,
        inputs=farmer_inputs,
    )

    print(
        ranked_crops[
            [
                "rank",
                "crop_name",
                "scientific_name",
                "overall_score",
                "temperature_score",
                "rainfall_score",
                "ph_score",
                "status",
                "limiting_factors",
            ]
        ].head(20)
    )

def print_crop_specific_results(results, y_train, X_train):
    # Crop-specific medians calculated from TRAINING data only
    train_medians = (
        pd.DataFrame({
            "crop_species": X_train["crop_species"].to_numpy(),
            "yield": np.asarray(y_train).ravel()
        })
        .groupby("crop_species")["yield"]
        .median()
    )

    
    # Global training median as fallback for unseen crops
    global_median = np.median(np.asarray(y_train).ravel())
    print(results)

    results["baseline_pred"] = (
        results["crop_species"]
        .map(train_medians)
        .fillna(global_median)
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

def train_crop_yield_model(X_train, X_test, y_train, y_test, model):
    """Train a crop yield prediction model and evaluate its performance."""
    
    # Train model
    if isinstance(model, CatBoostRegressor):
        model.fit(X_train, y_train, cat_features=["crop_species", "state","crop_type", "district"])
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

    # errors["absolute_error"] = (
    #     errors["actual"] - errors["predicted"]
    # ).abs()

    # print(errors["actual"].describe())
    # print(errors.nlargest(10, "absolute_error"))


    # Actual yields and predictions in original yield units
    results = pd.DataFrame({
        "crop_species": X_test["crop_species"].to_numpy(),
        "actual": np.asarray(y_test).ravel(),
        "y_pred": np.asarray(predictions).ravel()
    })

    # Print results
    #print_crop_specific_results(results, y_train, X_train)
    evaluate_feature_importance(model, X_train.columns)

    # Evaluate model
    mae = mean_absolute_error(y_test, predictions)
    rmse = mean_squared_error(y_test, predictions) ** 0.5
    r2 = r2_score(y_test, predictions)

    # Store results
    results = {
        "model": type(model).__name__,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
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


def evaluate_feature_importance(model, feature_names=None):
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

    # Tree-based models
    if hasattr(estimator, "feature_importances_"):
        importances = estimator.feature_importances_

        importance_df = pd.DataFrame({
            "feature": feature_names,
            "importance": importances
        }).sort_values("importance", ascending=False)

        print("Feature Importance:")
        print(importance_df)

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

        print("Linear Model Coefficients:")
        print(importance_df)

    else:
        print("This model does not expose feature importance or coefficients.")
        return None

    return importance_df

def create_models(preprocessor):
    # 1. Linear Regression
    linear_model = make_pipeline(
        preprocessor,
        LinearRegression()
    )

    # 2. Decision Tree
    decision_tree_model = TransformedTargetRegressor(
        regressor=Pipeline([
        ('preprocessor',preprocessor),
        ('model', DecisionTreeRegressor(
            max_depth=10,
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
        func=np.log1p,
        inverse_func=np.expm1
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
        func=np.log1p,
        inverse_func=np.expm1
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
        func=np.log1p,
        inverse_func=np.expm1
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

    catboost_model = CatBoostRegressor(
        iterations=500, #500, 1000
        learning_rate=0.05, # 0.03, 1
        depth=8, # 4, 6, 8
        #l2_leaf_reg=5, #3,5,10
        loss_function="RMSE",
        verbose=0,
        random_seed=42,
        #cat_features=["crop_species", "state","crop_type", "district"]
    )

    # 6. LightGBM
    lightgbm_model = TransformedTargetRegressor(
    regressor=Pipeline([
        ('preprocessor', preprocessor),
        ('model', LGBMRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=5,
            objective="regression",
            random_state=42,
            n_jobs=-1,
            verbosity=-1
        ))
        ]),
        func=np.log1p,
        inverse_func=np.expm1
    )

    extra_trees_model = TransformedTargetRegressor(
        regressor=Pipeline([
            ('preprocessor', preprocessor),
            ('model', ExtraTreesRegressor(
                n_estimators=300,
                max_features=1.0,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            ))
        ]),
        func=np.log1p,
        inverse_func=np.expm1
    )

    hist_gradient_model = TransformedTargetRegressor(
        regressor=Pipeline([
            ('preprocessor', preprocessor),
            ('model', HistGradientBoostingRegressor(
                max_iter=300,
                learning_rate=0.05,
                max_leaf_nodes=15,
                l2_regularization=1.0,
                random_state=42
            ))
        ]),
        func=np.log1p,
        inverse_func=np.expm1
    )

    ensemble = VotingRegressor(
        estimators=[
            ("xgboost", xgboost_model),
            ("linear", linear_model),
            ("lightgbm", lightgbm_model)
        ],
        weights=[1, 1, 1],
        n_jobs=-1
    )

    models = {
        "ensemble": ensemble, #0.41
        #"Hist Gradient Boosting": hist_gradient_model,
        #"Extra Trees Regressor": extra_trees_model,
        #"Linear Regression": linear_model, #0.39
        #"Decision Tree": decision_tree_model,
        #"Random Forest": random_forest_model,
        #"Gradient Boosting": gradient_boosting_model,
        #"XGBoost": xgboost_model, #0.36
        #"LightGBM": lightgbm_model, #0.35
        "CatBoost": catboost_model #0.4
    }

    return models

def main() -> None:
    # get features and target data
    X, y = load_yield_data_features()

    # optional feature processing (dependant on model)
    categorical_features = [ "crop_species","state", "crop_type", "district"]
    numerical_features = [
        'temperature_range',
        'avg_temp_max',
        'avg_temp_min',
        "diff_from_maxtmp",
        "diff_from_mintmp",
        "ph_diff", #remove
        "pH",
        "soc",
        "cec",
        "nitrogen",
        "clay",
        "total_rainfall", #remove
        # 'et0_fao_evapotranspiration',
        # 'sunshine_duration',
        # 'precipitation_hours',
        # 'shortwave_radiation_sum'
    ]

    # for col in categorical_features:
    #     X[col] = X[col].astype("category")

    #limit columns in X to only those in categorical_features and numerical_features
    X = X[categorical_features + numerical_features]

    # use 5 fold cross-validation with 5 repeats for model evaluation instead of just one time
    kf = KFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        #("scaler", StandardScaler()), #no need
    ])

    preprocessor = ColumnTransformer([
        ("categorical", categorical_pipeline, categorical_features),
        ("numerical", numerical_pipeline, numerical_features),
    ])

    #for hist_gradient model
    preprocessor_sparse = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ("num", StandardScaler(), numerical_features)
    ],
    sparse_threshold=0)

    #create models
    models_list = create_models(preprocessor)

    #train and evaluate models

    results_df = pd.DataFrame(columns=["Model", "MAE", "RMSE", "R2"])


    for name, model in models_list.items():

        r2_scores = []
        mae_scores = []
        rmse_scores = []

        for train_idx, test_idx in kf.split(X):

            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

            print(f"Evaluating {name}")

            model, results_1fold = train_crop_yield_model(X_train , X_test, y_train, y_test, model)
            r2_scores.append(results_1fold["R2"])
            mae_scores.append(results_1fold["MAE"])
            rmse_scores.append(results_1fold["RMSE"])

            print(results_1fold["R2"])

        results_5fold = {
            "Model": name,
            "MAE": np.mean(mae_scores),
            "RMSE": np.mean(rmse_scores),
            "R2": np.mean(r2_scores),
            "R2_std": np.std(r2_scores)
        }

        print(f"Results for {name} after 5-fold cross-validation:")
        print(f"Model: {results_5fold['Model']}")
        print(f"MAE:  {results_5fold['MAE']:.4f}")
        print(f"RMSE: {results_5fold['RMSE']:.4f}")
        print(f"R²: {results_5fold['R2']:.4f} ± {results_5fold['R2_std']:.4f}")

        results_df = pd.concat([results_df, pd.DataFrame( [results_5fold]) ], ignore_index=True)

        #final model
        #joblib.dump(model, MODEL_DATA_DIR / f"{name}.pkl")

    # save results
    output_path = output_path = MODEL_DATA_DIR / f"results.csv"
    results_df.to_csv(output_path, index=False)



if __name__ == "__main__":
    main()