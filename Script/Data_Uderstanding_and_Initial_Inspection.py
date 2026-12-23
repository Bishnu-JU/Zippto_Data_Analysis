for name, df in datasets.items():

    print("\n==============================")
    print("DATASET:", name)
    print("==============================")

    # Number of rows and columns
    print("Shape:", df.shape)

    # Column names
    print("Columns:", df.columns.tolist())

    # Data types
    print("\nData Types:")
    print(df.dtypes)

    # Dataset information
    print("\nDataset Information:")
    df.info()

    # Statistical summary
    print("\nStatistical Summary:")
    print(df.describe(include="all"))

    # Missing values
    print("\nMissing Values:")
    print(df.isnull().sum())

    # Duplicate records
    print("\nDuplicate Records:")
    print(df.duplicated().sum())