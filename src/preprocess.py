def preprocess(df):
    X = df[['Annual Income (k$)', 'Spending Score (1-100)']]
    return X