def add_ratio(df):
    df = df.copy()
    df["ratio"] = df.price / df.cost
    return df
