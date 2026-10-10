
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.model_selection import train_test_split
import pandas as pd


def handle_missing_values(df):
    df = df[df["price"] > 0].copy()

    for column in df.columns:
        if df[column].isnull().any():
            if pd.api.types.is_numeric_dtype(df[column]):
                df[column] = df[column].fillna(df[column].mean())
            else:
                mode_value = df[column].mode()
                if not mode_value.empty:
                    df[column] = df[column].fillna(mode_value[0])

    return df


def one_hot_encode_categorical_columns(df):
    categorical_columns = df.select_dtypes(
        include=["object", "str", "category", "string"]
    ).columns

    return pd.get_dummies(
        df,
        columns=categorical_columns,
        drop_first=True
    )


def transform_features(df):
    return df.drop("date", axis=1)


def load_and_preprocess_data(file_path):
    df = pd.read_csv(file_path)
    df = transform_features(df)
    df = handle_missing_values(df)
    df = one_hot_encode_categorical_columns(df)
    return df


def main():
    file_path = (
        r"C:\Users\Lan\Documents\Github\ROAD TO AIE"
        r"\ML\Datasets\PriceHouse.csv"
    )

    # 1. Load and preprocess data
    df = load_and_preprocess_data(file_path)

    # 2. Separate features and target
    X = df.drop("price", axis=1).to_numpy(dtype=float)
    y = df["price"].to_numpy(dtype=float)

    # 3. Split into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    # 4. Train the Scikit-learn model
    model = LinearRegression()
    model.fit(X_train, y_train)

    # 5. Make predictions
    predictions = model.predict(X_test)

    # 6. Evaluate the model
    results = pd.DataFrame({
        "Model": ["Scikit-learn Linear Regression"],
        "R2 Score": [r2_score(y_test, predictions)],
        "MAE": [mean_absolute_error(y_test, predictions)]
    })

    print("\nModel Evaluation:")
    print(results.to_string(index=False))

    # 7. Compare the first 10 predictions
    comparison = pd.DataFrame({
        "Actual Price": y_test[:10],
        "Predicted Price": predictions[:10]
    })

    print("\nFirst 10 Predictions:")
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()
