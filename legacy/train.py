"""Train the late-delivery model, log it to MLflow and promote it if it's good enough."""
import mlflow
import pandas as pd
from mlflow import MlflowClient
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from features import FEATURES, build_features
from settings import MODEL_NAME

MIN_AUC = 0.80
# MLflow saves sklearn models with skops, which only loads types you've said you trust.
TRUSTED_TYPES = ["sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"]


def main(path="data/deliveries.csv"):
    df = pd.read_csv(path)
    X, y = build_features(df), df["late"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=0)
    model.fit(X_train, y_train)
    auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])

    # The service needs each driver's late rate at prediction time.
    driver_stats = df.groupby("driver_id")["late"].mean().rename("driver_late_rate")
    driver_stats.to_csv("driver_stats.csv")

    with mlflow.start_run() as run:
        mlflow.log_params({"rows": len(df), "features": ",".join(FEATURES)})
        mlflow.log_metric("test_auc", auc)
        mlflow.log_artifact("driver_stats.csv")
        info = mlflow.sklearn.log_model(model, name="model", registered_model_name=MODEL_NAME,
                                        input_example=X_test.head(3),
                                        skops_trusted_types=TRUSTED_TYPES)

    version = info.registered_model_version
    if auc >= MIN_AUC:
        MlflowClient().set_registered_model_alias(MODEL_NAME, "production", version)
    print(f"test AUC {auc:.3f}  version {version}  promoted={auc >= MIN_AUC}")
    return auc, version


if __name__ == "__main__":
    main()
