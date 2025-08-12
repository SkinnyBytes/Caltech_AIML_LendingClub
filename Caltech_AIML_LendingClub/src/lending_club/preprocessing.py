from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TARGET_COLUMN_DEFAULT = "not.fully.paid"


@dataclass
class PreprocessResult:
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    preprocessor: ColumnTransformer
    feature_names: List[str]


def split_features_target(df: pd.DataFrame, target_column: str = TARGET_COLUMN_DEFAULT) -> Tuple[pd.DataFrame, pd.Series]:
    X = df.drop(columns=[target_column])
    y = df[target_column]
    return X, y


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    categorical_columns = [c for c in X.columns if X[c].dtype == "object" or str(X[c].dtype).startswith("category")]
    numeric_columns = [c for c in X.columns if c not in categorical_columns]

    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_columns),
            ("cat", categorical_pipeline, categorical_columns),
        ]
    )
    return preprocessor


def get_feature_names(preprocessor: ColumnTransformer) -> List[str]:
    feature_names: List[str] = []
    for name, transformer, columns in preprocessor.transformers_:
        if name == "remainder" and transformer == "drop":
            continue
        if hasattr(transformer, "named_steps") and "encoder" in transformer.named_steps:
            encoder = transformer.named_steps["encoder"]
            # type: ignore[attr-defined]
            encoder_feature_names = encoder.get_feature_names_out(columns)
            feature_names.extend(encoder_feature_names.tolist())
        else:
            feature_names.extend(list(columns))
    return feature_names


def preprocess_train_test(
    df: pd.DataFrame,
    target_column: str = TARGET_COLUMN_DEFAULT,
    test_size: float = 0.2,
    random_state: int = 42,
) -> PreprocessResult:
    X, y = split_features_target(df, target_column)
    preprocessor = build_preprocessor(X)
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y if y.nunique() <= 20 else None
    )

    X_train = preprocessor.fit_transform(X_train_raw)
    X_test = preprocessor.transform(X_test_raw)

    feature_names = get_feature_names(preprocessor)

    return PreprocessResult(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train.to_numpy(),
        y_test=y_test.to_numpy(),
        preprocessor=preprocessor,
        feature_names=feature_names,
    )


def transform_to_dataframe(preprocessor: ColumnTransformer, X: pd.DataFrame) -> pd.DataFrame:
    arr = preprocessor.transform(X)
    names = get_feature_names(preprocessor)
    return pd.DataFrame(arr, columns=names, index=X.index)


