import numpy as np
import pandas as pd

def data_cleaning(df):
    df = df.drop(
        columns=[
            "waterfront", "view", "sqft_above",
            "sqft_basement", "country",
            "statezip", "street"
        ],
        errors="ignore"
    )
    return df
def data_features_engineer(df, common_cities):
    df = df.copy()
    df["city"] = df["city"].str.strip()
    df["city"] = df["city"].apply(
        lambda x: x if x in common_cities else "other"
    )
    df["year"] = pd.to_datetime(df["date"]).dt.year
    df["age"] = np.where(
        df["yr_renovated"] > 0,
        df["year"] - df["yr_renovated"],
        df["year"] - df["yr_built"]
    )
    df = df.drop(
        columns=["date", "year", "yr_renovated", "yr_built"]
    )
    return df

def create_rooms(df):
    df = df.copy()
    df["rooms"] = df["bathrooms"] + df["bedrooms"]
    return df.drop(columns=["bathrooms", "bedrooms"])

def outlier_remove(df):
    df = df.copy()
    df["price_per_sqft"] = df["price"] / df["sqft_living"]
    df = df[df["sqft_living"] / df["rooms"] > 300].copy()
    df_out = pd.DataFrame()
    for city, subdf in df.groupby("city"):
        mean = subdf["price_per_sqft"].mean()
        std = subdf["price_per_sqft"].std(ddof=0)
        reduced_df = subdf[
            (subdf["price_per_sqft"] > mean - std) &
            (subdf["price_per_sqft"] <= mean + std)
        ]
        df_out = pd.concat(
            [df_out, reduced_df],
            ignore_index=True
        )
    return df_out.drop(columns=["price_per_sqft"])

def one_hot_encode_categorical_columns(df):
    categorical_columns = df.select_dtypes(
        include=["object", "str", "category", "string"]
    ).columns
    return pd.get_dummies(
    df,
    columns=categorical_columns,
    drop_first=False,
    dtype=float
    )   
class HousePricePreprocessor:
    def __init__(self):
        self.common_cities = None
        self.feature_columns = None
    def fit_transform(self, df):
        df = df[df["price"] > 0].copy()
        df = data_cleaning(df)
        cities = df["city"].str.strip()
        city_stats = cities.value_counts()
        self.common_cities = set(
            city_stats[city_stats > 5].index
        )
        df = data_features_engineer(
            df, self.common_cities
        )
        df = create_rooms(df)
        df = outlier_remove(df)
        X = df.drop(columns=["price"])
        y = df["price"].to_numpy(dtype=float)
        X = one_hot_encode_categorical_columns(X)
        self.feature_columns = X.columns.tolist()
        return X, y

    def transform(self, df):
        if self.feature_columns is None:
            raise ValueError("Preprocessor is not fitted.")

        df = df.drop(columns=["price"], errors="ignore")
        df = data_cleaning(df)
        df = data_features_engineer(
            df, self.common_cities
        )
        df = create_rooms(df)

        df = one_hot_encode_categorical_columns(df)
        df = df.reindex(
            columns=self.feature_columns,
            fill_value=0
        )
        return df.astype(float)