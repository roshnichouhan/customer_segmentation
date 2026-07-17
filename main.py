from src.data_loader import load_data
from src.preprocess import preprocess
from src.train_model import train_model
from src.visualize import visualize


def main():
    # Load dataset
    df = load_data("data/Mall_Customers.csv")

    # Display first 5 rows
    print(df.head())

    # Preprocess data
    X = preprocess(df)

    # Train K-Means model
    model = train_model(X)

    # Visualize clusters
    visualize(model, X)

    print("Training Completed Successfully!")


if __name__ == "__main__":
    main()