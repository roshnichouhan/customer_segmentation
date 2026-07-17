import matplotlib.pyplot as plt

def visualize(model, X):

    labels = model.predict(X)

    plt.figure(figsize=(8,6))

    plt.scatter(
        X.iloc[:,0],
        X.iloc[:,1],
        c=labels,
        cmap='rainbow'
    )

    plt.scatter(
        model.cluster_centers_[:,0],
        model.cluster_centers_[:,1],
        color='black',
        s=200,
        marker='X'
    )

    plt.xlabel("Annual Income")

    plt.ylabel("Spending Score")

    plt.title("Customer Segmentation")

    plt.savefig("outputs/clusters.png")

    plt.show()