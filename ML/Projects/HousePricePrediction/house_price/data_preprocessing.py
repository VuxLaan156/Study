import numpy as np
import pandas as pd

def data_cleaning(df):
    df = df.drop(['waterfront', 'view', 'sqft_above', 'sqft_basement', 'country', 'statezip', 'street'], axis = 'columns')
    df = df[df["price"] > 0].copy() 
    return df

def data_features_engineer(df):
    df.city = df.city.apply(lambda x: x.strip())
    city_stats = df.groupby('city')['city'].agg('count').sort_values(ascending = False)
    city_stats_less_than_5 = city_stats[city_stats <= 5]
    df.city = df.city.apply(lambda x: 'other' if x in city_stats_less_than_5 else x)
    df['year'] = pd.to_datetime(df['date']).dt.year
    df['age'] = np.where(
        df['yr_renovated'] > 0,
        df['year'] - df['yr_renovated'],
        df['year'] - df['yr_built']
    )
    df = df.drop(['date', 'year', 'yr_renovated', 'yr_built'], axis = 'columns')
    return df


def outlier_remove(df):
    df['rooms'] = df['bathrooms'] + df['bedrooms']
    df = df.drop(['bathrooms', 'bedrooms'], axis = 'columns')
    df['price_per_sqft'] = df['price'] / df['sqft_living']
    df = df[df["sqft_living"] / df["rooms"]  > 300].copy() 
    #print(df.shape)
    #print(df.price_per_sqft.describe())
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
        include=['object', 'str', 'category', 'string']
    ).columns

    df = pd.get_dummies(
        df,
        columns=categorical_columns,
        drop_first=True
    )
    return df
def load_and_preprocess_data(file_path):
    df = pd.read_csv(file_path)
    df = data_cleaning(df)
    df = data_features_engineer(df)
    df = outlier_remove(df)
    df = one_hot_encode_categorical_columns(df)
    return df





    
