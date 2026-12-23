cleaned_datasets = {}

for name, df in datasets.items():

    print("\nCleaning:", name)

    # Create a copy
    df = df.copy()

    # 1. Remove completely empty rows
    df.dropna(how="all", inplace=True)

    # 2. Remove completely empty columns
    df.dropna(axis=1, how="all", inplace=True)

    # 3. Remove duplicate records
    df.drop_duplicates(inplace=True)

    # 4. Remove leading and trailing spaces
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].str.strip()

    # 5. Replace empty strings with NaN
    df.replace(r'^\s*$', np.nan, regex=True, inplace=True)

    # 6. Handle missing numerical values
    numerical_cols = df.select_dtypes(include=np.number).columns

    for col in numerical_cols:
        df[col] = df[col].fillna(df[col].median())

    # 7. Handle missing categorical values
    categorical_cols = df.select_dtypes(include="object").columns

    for col in categorical_cols:

        if df[col].notna().any():
            df[col] = df[col].fillna(df[col].mode()[0])

    # Store cleaned dataset
    cleaned_datasets[name] = df

    print("Cleaning completed!")
    print("Final Shape:", df.shape)