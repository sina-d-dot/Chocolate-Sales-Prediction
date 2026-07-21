import joblib
import pandas as pd
import argparse

from config import (
    MODEL_PATH,
    DATA_PATH
)

from preprocess import DataPreprocessor

class ModelPredictor:

    def __init__(self):

        self.model = joblib.load(MODEL_PATH)

        self.preprocessor = DataPreprocessor()

        self.df = None

    def load_data(self, file_path):

        self.df = pd.read_csv(file_path)

        return self.df
    
    def preprocess(self):

        self.df = self.preprocessor.transform(self.df)

        return self.df
    
    def predict(self):

        if "Amount" in self.df.columns:

           X = self.df.drop(columns=["Amount"])

        else:

           X = self.df

        predictions = self.model.predict(X)

        self.df["Predicted_Amount"] = predictions

        return self.df
    
    # --------------------------
    # Run Prediction Pipeline
    # --------------------------
    def run(self, file_path):

        print("Loading Data...")
        self.load_data(file_path)

        print("Preprocessing Data...")
        self.preprocess()

        print("Predicting...")
        predictions = self.predict()

        print("Prediction Completed Successfully!")

        predictions.to_csv(

        args.output,

        index=False

        )
        print("Predictions saved as predictions.csv")

        return predictions
    

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "file",

        type=str,

        help="Path to input csv file"

    )
    parser.add_argument(

    "--output",

    default="predictions.csv",

    help="Output csv file"

    )

    args = parser.parse_args()

    predictor = ModelPredictor()

    predictions = predictor.run(args.file)

    print(predictions.head())