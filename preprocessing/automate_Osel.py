import pandas as pd
import os
from sklearn.preprocessing import MinMaxScaler, LabelEncoder

def load_data(file_path):
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
    return pd.read_csv(file_path)

def preprocess_data(df):
    df = df.drop_duplicates()

    # Outlier Handling
    num_col = df.select_dtypes(include=["int64", "float64"]).columns

    for column in num_col:
        q1 = df[column].quantile(0.25)
        q3 = df[column].quantile(0.75)
        iqr = q3 - q1

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        df = df[(df[column] >= lower) & (df[column] <= upper)]
    
    # Data Binning
    bins = [0, 20, 50, 100]
    labels = ["Young", "Adult", "Senior"]

    df["Age Group"] = pd.cut(df["Age"], bins=bins, labels=labels)
    df = df.drop(columns=["Age"])

    # Normalization
    scaler = MinMaxScaler()
    num_col = df.select_dtypes(include=["int64", "float64"]).columns

    df[num_col] = scaler.fit_transform(df[num_col])

    # Label Encoding
    order = {'Young': 0, 'Adult': 1, 'Senior': 2}
    df["Age Group"] = df["Age Group"].map(order)

    order = {'Male': 0, 'Female': 1}
    df["Gender"] = df["Gender"].map(order)

    order = {'No Liver Disease': 0, 'Liver Disease': 1}
    df["Selector"] = df["Selector"].map(order)

    return df

def save_data(df, output_folder, filename):
    os.makedirs(output_folder, exist_ok=True)
        
    output_path = os.path.join(output_folder, filename)
    df.to_csv(output_path, index=False)
    print(f"Preprocessed data saved successfully in: {output_path}")

def main():
    input_file = "../liver_patient_raw.csv"
    output_dir = "liver_patient_preprocessing"
    output_filename = "liver_patient_preprocessing.csv"

    try:
        print("Starting automation...")
        raw_df = load_data(input_file)
        processed_df = preprocess_data(raw_df)
        save_data(processed_df, output_dir, output_filename)
        print("Preprocessing Complete.")
    
    except Exception as e:
        print(f"There was a problem: {e}")

if __name__ == "__main__":
    main()