"""
Machine Learning model with Optuna hyperparameter tuning for sales prediction.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import optuna
from optuna.samplers import TPESampler
import joblib
import warnings
warnings.filterwarnings('ignore')
from typing import Dict, Any


class SalesMLModel:
    """ML model for sales/revenue prediction with Optuna hyperparameter tuning."""

    def __init__(self, df: pd.DataFrame, target: str = 'Revenue'):
        self.df = df.copy()
        self.target = target
        self.model = None
        self.best_params = None
        self.feature_columns = None
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self._prepare_features()

    def _prepare_features(self) -> None:
        """Prepare features for ML model."""
        # Select relevant features
        categorical_cols = ['Country', 'Region', 'City', 'Product_Category',
                           'Product_Sub_Category', 'Customer_Segment',
                           'Order_Priority', 'Shipping_Mode', 'Payment_Method']

        numeric_cols = ['Quantity', 'Unit_Price', 'Unit_Cost', 'Discount',
                       'Shipping_Cost', 'Latitude', 'Longitude',
                       'Year', 'Month', 'Quarter', 'DayOfWeek']

        # Encode categorical variables
        df_encoded = self.df.copy()
        for col in categorical_cols:
            if col in df_encoded.columns:
                le = LabelEncoder()
                df_encoded[f'{col}_encoded'] = le.fit_transform(df_encoded[col].astype(str))
                self.label_encoders[col] = le

        # Feature columns
        encoded_cats = [f'{c}_encoded' for c in categorical_cols if c in df_encoded.columns]
        self.feature_columns = encoded_cats + [c for c in numeric_cols if c in df_encoded.columns]

        # Prepare X and y
        self.X = df_encoded[self.feature_columns].fillna(0)
        self.y = df_encoded[self.target].fillna(0)

        # Split data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=0.2, random_state=42
        )

        # Scale features
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)

    def objective_rf(self, trial: optuna.Trial) -> float:
        """Optuna objective for Random Forest."""
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 50, 300),
            'max_depth': trial.suggest_int('max_depth', 3, 20),
            'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
            'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 10),
            'max_features': trial.suggest_categorical('max_features', ['sqrt', 'log2', None]),
            'bootstrap': trial.suggest_categorical('bootstrap', [True, False]),
            'random_state': 42,
            'n_jobs': -1
        }

        model = RandomForestRegressor(**params)
        scores = cross_val_score(model, self.X_train_scaled, self.y_train,
                                cv=3, scoring='neg_mean_squared_error', n_jobs=-1)
        return -scores.mean()

    def objective_gb(self, trial: optuna.Trial) -> float:
        """Optuna objective for Gradient Boosting."""
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 50, 300),
            'max_depth': trial.suggest_int('max_depth', 3, 10),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
            'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 10),
            'random_state': 42
        }

        model = GradientBoostingRegressor(**params)
        scores = cross_val_score(model, self.X_train_scaled, self.y_train,
                                cv=3, scoring='neg_mean_squared_error', n_jobs=-1)
        return -scores.mean()

    def objective_ridge(self, trial: optuna.Trial) -> float:
        """Optuna objective for Ridge Regression."""
        params = {
            'alpha': trial.suggest_float('alpha', 1e-4, 100, log=True),
            'solver': trial.suggest_categorical('solver', ['auto', 'svd', 'cholesky', 'lsqr', 'saga']),
            'random_state': 42
        }

        model = Ridge(**params)
        scores = cross_val_score(model, self.X_train_scaled, self.y_train,
                                cv=3, scoring='neg_mean_squared_error', n_jobs=-1)
        return -scores.mean()

    def tune_hyperparameters(self, model_type: str = 'rf',
                            n_trials: int = 50,
                            timeout: int = 300) -> Dict[str, Any]:
        """Run Optuna hyperparameter tuning."""
        # Select objective function
        objectives = {
            'rf': self.objective_rf,
            'gb': self.objective_gb,
            'ridge': self.objective_ridge
        }

        if model_type not in objectives:
            raise ValueError(f"Unknown model type: {model_type}")

        # Create study
        study = optuna.create_study(
            direction='minimize',
            sampler=TPESampler(seed=42)
        )

        # Run optimization
        study.optimize(objectives[model_type], n_trials=n_trials, timeout=timeout)

        self.best_params = study.best_params
        self.best_model_type = model_type

        # Train final model with best params
        self._train_best_model()

        return {
            'best_params': study.best_params,
            'best_value': study.best_value,
            'n_trials': len(study.trials),
            'model_type': model_type
        }

    def _train_best_model(self) -> None:
        """Train the best model with optimized hyperparameters."""
        if self.best_model_type == 'rf':
            self.model = RandomForestRegressor(**self.best_params, random_state=42, n_jobs=-1)
        elif self.best_model_type == 'gb':
            self.model = GradientBoostingRegressor(**self.best_params, random_state=42)
        elif self.best_model_type == 'ridge':
            self.model = Ridge(**self.best_params, random_state=42)

        self.model.fit(self.X_train_scaled, self.y_train)

    def evaluate(self) -> Dict[str, Any]:
        """Evaluate model on test set."""
        if self.model is None:
            return {'error': 'Model not trained yet'}

        y_pred = self.model.predict(self.X_test_scaled)

        return {
            'mse': float(mean_squared_error(self.y_test, y_pred)),
            'rmse': float(np.sqrt(mean_squared_error(self.y_test, y_pred))),
            'mae': float(mean_absolute_error(self.y_test, y_pred)),
            'r2': float(r2_score(self.y_test, y_pred)),
            'test_samples': len(self.y_test)
        }

    def get_feature_importance(self, top_n: int = 15) -> Dict[str, float]:
        """Get feature importance from trained model."""
        if self.model is None:
            return {}

        if hasattr(self.model, 'feature_importances_'):
            importances = self.model.feature_importances_
        elif hasattr(self.model, 'coef_'):
            importances = np.abs(self.model.coef_)
        else:
            return {}

        feature_importance = dict(zip(self.feature_columns, importances))
        sorted_importance = dict(sorted(feature_importance.items(),
                                       key=lambda x: x[1], reverse=True))
        return dict(list(sorted_importance.items())[:top_n])

    def predict(self, input_data: pd.DataFrame) -> np.ndarray:
        """Make predictions on new data."""
        if self.model is None:
            raise ValueError("Model not trained yet")

        # Prepare input data same way as training data
        df_encoded = input_data.copy()
        for col, le in self.label_encoders.items():
            if col in df_encoded.columns:
                # Handle unseen categories
                df_encoded[f'{col}_encoded'] = df_encoded[col].astype(str).apply(
                    lambda x: le.transform([x])[0] if x in le.classes_ else -1
                )

        X_input = df_encoded[self.feature_columns].fillna(0)
        X_input_scaled = self.scaler.transform(X_input)
        return self.model.predict(X_input_scaled)

    def stability_check(self, n_runs: int = 5) -> Dict[str, Any]:
        """Check model stability across multiple runs."""
        if self.best_params is None:
            return {'error': 'No best params found. Run tune_hyperparameters first.'}

        scores = []
        for i in range(n_runs):
            # A different train/test split and seed each run, with the tuned settings
            X_train, X_test, y_train, y_test = train_test_split(
                self.X, self.y, test_size=0.2, random_state=i
            )
            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train)
            X_test = scaler.transform(X_test)

            if self.best_model_type == 'rf':
                model = RandomForestRegressor(**self.best_params, random_state=i, n_jobs=-1)
            elif self.best_model_type == 'gb':
                model = GradientBoostingRegressor(**self.best_params, random_state=i)
            else:
                model = Ridge(**self.best_params, random_state=i)

            model.fit(X_train, y_train)
            scores.append(float(r2_score(y_test, model.predict(X_test))))

        return {
            'r2_scores': scores,
            'mean_r2': float(np.mean(scores)),
            'std_r2': float(np.std(scores)),
            'min_r2': float(np.min(scores)),
            'max_r2': float(np.max(scores)),
            'stability': 'Stable' if np.std(scores) < 0.02 else 'Unstable'
        }

    def save_model(self, path: str = 'models/sales_model.pkl') -> None:
        """Save model and preprocessing objects."""
        import os
        os.makedirs(os.path.dirname(path), exist_ok=True)

        model_data = {
            'model': self.model,
            'best_params': self.best_params,
            'best_model_type': self.best_model_type,
            'feature_columns': self.feature_columns,
            'label_encoders': self.label_encoders,
            'scaler': self.scaler,
            'target': self.target
        }
        joblib.dump(model_data, path)

    def load_model(self, path: str) -> None:
        """Load model and preprocessing objects."""
        model_data = joblib.load(path)
        self.model = model_data['model']
        self.best_params = model_data['best_params']
        self.best_model_type = model_data['best_model_type']
        self.feature_columns = model_data['feature_columns']
        self.label_encoders = model_data['label_encoders']
        self.scaler = model_data['scaler']
        self.target = model_data['target']


def train_sales_model(df: pd.DataFrame, target: str = 'Revenue',
                     model_type: str = 'rf', n_trials: int = 30) -> SalesMLModel:
    """Convenience function to train a sales prediction model."""
    ml_model = SalesMLModel(df, target)
    ml_model.tune_hyperparameters(model_type=model_type, n_trials=n_trials)
    return ml_model