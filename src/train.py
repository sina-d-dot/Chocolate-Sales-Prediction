import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

from config import (
    DATA_PATH,
    MODEL_PATH,
    TARGET,
    TEST_SIZE,
    RANDOM_STATE
)

from preprocess import DataPreprocessor


class ModelTrainer:
    from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

    import numpy as np

    def __init__(self):

        self.df = None

        self.preprocessor = DataPreprocessor()

        self.model = None
    

    # --------------------------
    # Load Dataset
    # --------------------------
    def load_data(self):

        self.df = pd.read_csv(DATA_PATH)

        return self.df
    

    # --------------------------
    # Data Preprocessing
    # --------------------------
    def preprocess(self):

        self.df = self.preprocessor.transform(self.df)

        return self.df
    

    # --------------------------
    # Train / Test Split
    # --------------------------
    def split_data(self):

        X = self.df.drop(columns=[TARGET])

        y = self.df[TARGET]

        X_train, X_test, y_train, y_test = train_test_split(

            X,
            y,

            test_size=TEST_SIZE,

            random_state=RANDOM_STATE

        )

        return X_train, X_test, y_train, y_test
    
    # --------------------------
    # Train Model
    # --------------------------
    def train_model(self, X_train, y_train):

        self.model = XGBRegressor(

        n_estimators=200,

        max_depth=5,

        learning_rate=0.1,

        random_state=RANDOM_STATE

    )

        self.model.fit(

        X_train,

        y_train

    )

        return self.model
    

    # --------------------------
    # Evaluate Model
    # --------------------------
    def evaluate_model(

        self,

        X_test,

        y_test

    ):

        y_pred = self.model.predict(

        X_test

    )

        mae = mean_absolute_error(

        y_test,

        y_pred

    )

        mse = mean_squared_error(

        y_test,

        y_pred

    )

        rmse = np.sqrt(

        mse

    )

        r2 = r2_score(

         y_test,

         y_pred

    )

        print(f"MAE : {mae:.3f}")

        print(f"MSE : {mse:.3f}")

        print(f"RMSE: {rmse:.3f}")

        print(f"R²  : {r2:.3f}")

        return {

        "MAE": mae,

        "MSE": mse,

        "RMSE": rmse,

        "R2": r2

    }

    # --------------------------
    # Save Model
    # --------------------------
    def save_model(self):

        joblib.dump(

        self.model,

        MODEL_PATH

    )

        print("Model Saved Successfully.")

    # --------------------------
    # Run Training Pipeline
    # --------------------------
    def run(self):

        print("Loading Data...")
        self.load_data()

        print("Preprocessing Data...")
        self.preprocess()

        print("Splitting Data...")
        X_train, X_test, y_train, y_test = self.split_data()

        print("Training Model...")
        self.train_model(X_train, y_train)

        print("Evaluating Model...")
        self.evaluate_model(X_test, y_test)

        print("Saving Model...")
        self.save_model()

        print("Training Completed Successfully!")


if __name__ == "__main__":

    trainer = ModelTrainer()

    trainer.run()