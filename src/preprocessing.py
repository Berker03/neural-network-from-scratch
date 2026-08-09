import pandas as pd
from sklearn.model_selection import train_test_split


def load_and_preprocess_data(filepath):
    """
    This function loads the dataset from a given file path, preprocesses the data
    by converting all columns to numeric, dropping specific columns and rows with
    negative values or NaNs, splits the data into training, validation, and testing
    sets, and finally applies Min-Max scaling to standardize the features and
    target variable.

    Parameters:
        filepath (str): The path to the dataset file.

    Returns:
        tuple: Contains scaled training, validation, and test sets for both
        features (X) and the target variable (y).
    """

    # Load the dataset from an Excel file
    df = pd.read_excel(filepath)

    # Convert all column values to numeric, turning non-numeric values into NaN
    df = df.apply(pd.to_numeric, errors="coerce")

    # Drop the columns 'FARL' and 'FPEXT' as a result of feature selection
    df = df.drop(["FARL", "FPEXT"], axis=1)

    # Remove rows containing any negative values across all columns
    df = df[(df >= 0).all(axis=1)]

    # Drop rows with any NaN values to ensure data quality
    df = df.dropna()

    # Split the data into features (X) and the target variable (y)
    X = df.drop("Index flood", axis=1)
    y = df["Index flood"]

    # Split dataset into training and remainder sets,
    # then split remainder into validation and test sets without shuffling
    X_train, X_remainder, y_train, y_remainder = train_test_split(
        X,
        y,
        test_size=0.4,
        random_state=42,
        shuffle=False,
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_remainder,
        y_remainder,
        test_size=0.5,
        random_state=42,
        shuffle=False,
    )

    # Combine training and validation sets for Min-Max calculation
    X_combined = pd.concat([X_train, X_val])
    y_combined = pd.concat([y_train, y_val])

    # Define a function to apply Min-Max scaling to the data
    def standardize_data(X, Min=None, Max=None):
        """
        Scales the input data using Min-Max scaling to a range of [0.1, 0.9].

        Parameters:
            X (DataFrame): The data to be scaled.
            Min (Series): Minimum values for each column.
            Max (Series): Maximum values for each column.

        Returns:
            DataFrame: The scaled data.
            Series: Minimum values used for scaling.
            Series: Maximum values used for scaling.
        """

        if Min is None or Max is None:
            Min = X.min()
            Max = X.max()

        X_scaled = 0.8 * ((X - Min) / (Max - Min)) + 0.1

        return X_scaled, Min, Max

    # Scale features
    X_combined_scaled, X_Min, X_Max = standardize_data(X_combined)

    X_train_scaled = X_combined_scaled.loc[X_train.index]
    X_val_scaled = X_combined_scaled.loc[X_val.index]

    X_test_scaled, _, _ = standardize_data(
        X_test,
        X_Min,
        X_Max,
    )

    # Scale target variable
    y_combined_scaled, y_Min, y_Max = standardize_data(
        y_combined.to_frame()
    )

    y_train_scaled = y_combined_scaled.loc[y_train.index]
    y_val_scaled = y_combined_scaled.loc[y_val.index]

    y_test_scaled, _, _ = standardize_data(
        y_test.to_frame(),
        y_Min,
        y_Max,
    )

    return (
        X_train_scaled,
        X_val_scaled,
        X_test_scaled,
        y_train_scaled,
        y_val_scaled,
        y_test_scaled,
    )


if __name__ == "__main__":
    filepath = "../data/original/data.xlsx"

    X_train_scaled, X_val_scaled, X_test_scaled, \
        y_train_scaled, y_val_scaled, y_test_scaled = \
        load_and_preprocess_data(filepath)

    preprocessed_dir = "../data/preprocessed/"

    X_train_scaled.to_csv(
        preprocessed_dir + "X_train_scaled.csv",
        index=False,
    )

    X_val_scaled.to_csv(
        preprocessed_dir + "X_val_scaled.csv",
        index=False,
    )

    X_test_scaled.to_csv(
        preprocessed_dir + "X_test_scaled.csv",
        index=False,
    )

    y_train_scaled.to_csv(
        preprocessed_dir + "y_train_scaled.csv",
        index=False,
    )

    y_val_scaled.to_csv(
        preprocessed_dir + "y_val_scaled.csv",
        index=False,
    )

    y_test_scaled.to_csv(
        preprocessed_dir + "y_test_scaled.csv",
        index=False,
    )