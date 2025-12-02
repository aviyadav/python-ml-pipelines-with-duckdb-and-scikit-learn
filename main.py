import duckdb

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


def main():
    print("Hello from python-ml-pipelines-with-duckdb-and-scikit-learn!")
    # duckdb.sql("CREATE TABLE titanic AS FROM 'data/titanic.csv'")

    # result = duckdb.sql("SELECT * FROM titanic LIMIT 5;").df()
    # print(result)

    query = """
        SELECT
            CASE WHEN Sex = 'male' THEN 0 ELSE 1 END AS sex,
            CASE 
                WHEN Embarked = 'C' THEN 0
                WHEN Embarked = 'Q' THEN 1
                WHEN Embarked = 'S' THEN 2
                ELSE NULL
            END AS embarked,
            Pclass,
            Age,
            Fare,
            SibSp,
            Parch,
            Survived
        FROM 'data/titanic.parquet'
        WHERE Age IS NOT NULL AND Embarked IS NOT NULL
    """
    df = duckdb.sql(query).df()
    print(df.head())

    x = df.drop(columns=['Survived'])
    y = df['Survived']

    X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.2)
    model = RandomForestClassifier(n_estimators=100)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    print("Accuracy:", accuracy_score(y_test, predictions))

    df = duckdb.sql("""
        SELECT
            Pclass,
            AVG(Age) as avg_age,
            AVG(Fare) as avg_fare,
            COUNT(*) as count
        FROM 'data/titanic.parquet'
        GROUP BY Pclass
    """).df()

    print(df)


def csv_to_parquet(csv_file: str, parquet_file: str):
    duckdb.sql(f"""
        COPY (
            SELECT * FROM '{csv_file}'
        ) TO '{parquet_file}' (FORMAT PARQUET);
    """)

if __name__ == "__main__":
    # csv_to_parquet('data/titanic.csv', 'data/titanic.parquet')
    main()
