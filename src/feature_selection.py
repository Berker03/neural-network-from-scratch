import pandas as pd
import matplotlib.pyplot as plt


def load_and_preprocess_data(filepath):
    # Load the dataset
    df = pd.read_excel(filepath)

    # Convert columns to numeric, converting non-numeric values to NaN
    df = df.apply(pd.to_numeric, errors="coerce")

    # Drop rows with any negative values
    df = df[(df >= 0).all(axis=1)]

    # Drop rows with any NaN values
    df = df.dropna()

    return df


def compute_correlations(df):
    # Compute the correlation matrix
    correlation_matrix = df.corr()

    # Get correlations of features with 'Index flood'
    target_correlation = correlation_matrix["Index flood"].sort_values(
        ascending=False
    )

    return target_correlation


def plot_correlations(target_correlation):
    # Plot correlations for visual analysis
    plt.figure(figsize=(10, 6))

    target_correlation.drop("Index flood").plot(kind="bar")

    plt.title("Correlation of Features with Index Flood")
    plt.xlabel("Feature")
    plt.ylabel("Correlation Coefficient")
    plt.grid(True)

    plt.show()


if __name__ == "__main__":
    filepath = "../data/original/data.xlsx"

    df = load_and_preprocess_data(filepath)

    target_correlation = compute_correlations(df)

    plot_correlations(target_correlation)

    # Print correlation values for detailed inspection
    print(target_correlation.drop("Index flood"))