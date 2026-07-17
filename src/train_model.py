import joblib
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

def train_model(X):

    inertia = []

    for i in range(1,11):

        model = KMeans(
            n_clusters=i,
            random_state=42,
            n_init=10
        )

        model.fit(X)

        inertia.append(model.inertia_)

    plt.figure(figsize=(7,5))
    plt.plot(range(1,11), inertia, marker='o')
    plt.xlabel("Number of Clusters")
    plt.ylabel("WCSS")
    plt.title("Elbow Method")
    plt.savefig("outputs/elbow_plot.png")
    plt.close()

    model = KMeans(
        n_clusters=5,
        random_state=42,
        n_init=10
    )

    model.fit(X)

    joblib.dump(model,"models/kmeans.pkl")

    return model