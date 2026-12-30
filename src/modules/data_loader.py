"""
Data loading and preprocessing module for Global Retail Sales Analytics Dataset.
Handles data cleaning, profiling, and quality checks using Pandas, NumPy, and DuckDB.
"""
import os
import threading
from pathlib import Path
import pandas as pd
import numpy as np
import duckdb
from typing import Optional, Dict, Any
import warnings
warnings.filterwarnings('ignore')

DEFAULT_DATA_PATH = str(Path(__file__).resolve().parents[2] / "data" / "01Global_Retail_Sales_Analytics_Dataset.csv")


class DataLoader:
    """Load, clean, and profile the Global Retail Sales Analytics Dataset."""

    def __init__(self, data_path: str = DEFAULT_DATA_PATH):
        self.data_path = data_path
        self.df: Optional[pd.DataFrame] = None
        self.conn = duckdb.connect(database=':memory:')
        # One connection is shared by all browser sessions, so queries take turns
        self._lock = threading.Lock()

    def load_data(self, nrows: Optional[int] = None) -> pd.DataFrame:
        """Load the dataset from CSV or generate sample data if file doesn't exist."""
        if os.path.exists(self.data_path):
            self.df = pd.read_csv(self.data_path, nrows=nrows)
            print(f"Loaded {len(self.df)} rows from {self.data_path}")
        else:
            print("Dataset not found. Generating sample data...")
            self.df = self._generate_sample_data(nrows or 25000)
            # Save generated sample for future use
            os.makedirs(os.path.dirname(self.data_path), exist_ok=True)
            self.df.to_csv(self.data_path, index=False)
            print(f"Generated and saved {len(self.df)} sample rows to {self.data_path}")

        self._clean_data()
        self._register_with_duckdb()
        return self.df

    def _generate_sample_data(self, n_rows: int = 25000) -> pd.DataFrame:
        """Generate synthetic data matching the Global Retail Sales Analytics Dataset structure."""
        np.random.seed(42)

        # Define categories and their subcategories
        categories = {
            'Bikes': ['Mountain Bikes', 'Road Bikes', 'Touring Bikes', 'Electric Bikes'],
            'Accessories': ['Helmets', 'Locks', 'Lights', 'Pumps', 'Bags'],
            'Clothing': ['Jerseys', 'Shorts', 'Gloves', 'Shoes', 'Jackets'],
            'Components': ['Brakes', 'Drivetrain', 'Wheels', 'Frames', 'Handlebars']
        }

        countries = ['United States', 'United Kingdom', 'Germany', 'France', 'Australia', 'Canada', 'Japan']
        regions = {
            'United States': ['California', 'New York', 'Texas', 'Florida', 'Washington'],
            'United Kingdom': ['England', 'Scotland', 'Wales'],
            'Germany': ['Bavaria', 'Berlin', 'Hamburg'],
            'France': ['Ile-de-France', 'Provence', 'Occitanie'],
            'Australia': ['New South Wales', 'Victoria', 'Queensland'],
            'Canada': ['Ontario', 'British Columbia', 'Quebec'],
            'Japan': ['Tokyo', 'Osaka', 'Kanagawa']
        }

        cities = {
            'California': ['Los Angeles', 'San Francisco', 'San Diego'],
            'New York': ['New York City', 'Buffalo', 'Rochester'],
            'Texas': ['Houston', 'Dallas', 'Austin'],
            'Florida': ['Miami', 'Orlando', 'Tampa'],
            'Washington': ['Seattle', 'Spokane', 'Tacoma'],
            'England': ['London', 'Manchester', 'Birmingham'],
            'Scotland': ['Glasgow', 'Edinburgh', 'Aberdeen'],
            'Wales': ['Cardiff', 'Swansea', 'Newport'],
            'Bavaria': ['Munich', 'Nuremberg', 'Augsburg'],
            'Berlin': ['Berlin'],
            'Hamburg': ['Hamburg'],
            'Ile-de-France': ['Paris', 'Versailles'],
            'Provence': ['Marseille', 'Aix-en-Provence'],
            'Occitanie': ['Toulouse', 'Montpellier'],
            'New South Wales': ['Sydney', 'Newcastle', 'Wollongong'],
            'Victoria': ['Melbourne', 'Geelong'],
            'Queensland': ['Brisbane', 'Gold Coast'],
            'Ontario': ['Toronto', 'Ottawa'],
            'British Columbia': ['Vancouver', 'Victoria'],
            'Quebec': ['Montreal', 'Quebec City'],
            'Tokyo': ['Tokyo'],
            'Osaka': ['Osaka'],
            'Kanagawa': ['Yokohama', 'Kawasaki']
        }

        segments = ['Consumer', 'Corporate', 'Home Office']
        priorities = ['High', 'Medium', 'Low', 'Critical']
        ship_modes = ['Standard Class', 'Second Class', 'First Class', 'Same Day']
        payment_methods = ['Credit Card', 'PayPal', 'Bank Transfer', 'Apple Pay', 'Google Pay']

        # Generate dates from 2019-01-01 to 2026-04-17
        start_date = pd.Timestamp('2019-01-01')
        end_date = pd.Timestamp('2026-04-17')
        date_range = (end_date - start_date).days

        data = []
        for i in range(n_rows):
            # Random date
            random_days = np.random.randint(0, date_range)
            date = start_date + pd.Timedelta(days=random_days)
            date = date + pd.Timedelta(hours=np.random.randint(0, 24), minutes=np.random.randint(0, 60))

            country = np.random.choice(countries)
            region = np.random.choice(regions[country])
            city = np.random.choice(cities[region])

            category = np.random.choice(list(categories.keys()))
            sub_category = np.random.choice(categories[category])

            # Product ID and name
            product_id = f"{category[:3].upper()}-{sub_category[:3].upper()}-{np.random.randint(1000, 9999)}"
            product_name = f"{sub_category} {np.random.choice(['Pro', 'Elite', 'Standard', 'Premium', 'Basic'])} {np.random.randint(100, 999)}"

            customer_segment = np.random.choice(segments, p=[0.5, 0.3, 0.2])
            customer_id = f"CUST-{np.random.randint(10000, 99999)}"
            customer_name = f"Customer {customer_id}"

            order_id = f"ORD-{date.year}-{np.random.randint(100000, 999999)}"
            order_priority = np.random.choice(priorities, p=[0.15, 0.45, 0.3, 0.1])

            quantity = np.random.randint(1, 20)
            unit_price = round(np.random.uniform(10, 500), 2)
            unit_cost = round(unit_price * np.random.uniform(0.4, 0.8), 2)
            discount = round(np.random.choice([0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]), 2)
            shipping_cost = round(np.random.uniform(5, 50), 2)
            shipping_mode = np.random.choice(ship_modes)
            payment_method = np.random.choice(payment_methods)

            revenue = round(quantity * unit_price * (1 - discount), 2)
            profit = round(revenue - (quantity * unit_cost) - shipping_cost, 2)

            # Lat/Long approximate for city
            lat_long = {
                'Los Angeles': (34.05, -118.24), 'San Francisco': (37.77, -122.42), 'San Diego': (32.72, -117.16),
                'New York City': (40.71, -74.01), 'Buffalo': (42.89, -78.88), 'Rochester': (43.16, -77.61),
                'Houston': (29.76, -95.37), 'Dallas': (32.78, -96.80), 'Austin': (30.27, -97.74),
                'Miami': (25.76, -80.19), 'Orlando': (28.54, -81.38), 'Tampa': (27.95, -82.46),
                'Seattle': (47.61, -122.33), 'Spokane': (47.66, -117.43), 'Tacoma': (47.25, -122.44),
                'London': (51.51, -0.13), 'Manchester': (53.48, -2.24), 'Birmingham': (52.49, -1.89),
                'Glasgow': (55.86, -4.25), 'Edinburgh': (55.95, -3.19), 'Aberdeen': (57.15, -2.09),
                'Cardiff': (51.48, -3.18), 'Swansea': (51.62, -3.94), 'Newport': (51.59, -2.99),
                'Munich': (48.14, 11.58), 'Nuremberg': (49.45, 11.08), 'Augsburg': (48.37, 10.90),
                'Berlin': (52.52, 13.41), 'Hamburg': (53.55, 9.99),
                'Paris': (48.86, 2.35), 'Versailles': (48.80, 2.13),
                'Marseille': (43.30, 5.37), 'Aix-en-Provence': (43.53, 5.45),
                'Toulouse': (43.60, 1.44), 'Montpellier': (43.61, 3.88),
                'Sydney': (-33.87, 151.21), 'Newcastle': (-32.93, 151.78), 'Wollongong': (-34.42, 150.89),
                'Melbourne': (-37.81, 144.96), 'Geelong': (-38.15, 144.36),
                'Brisbane': (-27.47, 153.03), 'Gold Coast': (-28.00, 153.43),
                'Toronto': (43.65, -79.38), 'Ottawa': (45.42, -75.69),
                'Vancouver': (49.28, -123.12), 'Victoria': (48.43, -123.37),
                'Montreal': (45.50, -73.57), 'Quebec City': (46.81, -71.21),
                'Tokyo': (35.68, 139.69), 'Osaka': (34.69, 135.50),
                'Yokohama': (35.44, 139.64), 'Kawasaki': (35.53, 139.70)
            }
            lat, lon = lat_long.get(city, (0, 0))
            lat += np.random.normal(0, 0.01)
            lon += np.random.normal(0, 0.01)

            data.append({
                'Date': date,
                'Country': country,
                'Region': region,
                'City': city,
                'Latitude': round(lat, 4),
                'Longitude': round(lon, 4),
                'Product_Category': category,
                'Product_Sub_Category': sub_category,
                'Product_Name': product_name,
                'Product_ID': product_id,
                'Customer_Segment': customer_segment,
                'Customer_ID': customer_id,
                'Customer_Name': customer_name,
                'Order_ID': order_id,
                'Order_Priority': order_priority,
                'Quantity': quantity,
                'Unit_Price': unit_price,
                'Unit_Cost': unit_cost,
                'Discount': discount,
                'Shipping_Cost': shipping_cost,
                'Revenue': revenue,
                'Profit': profit,
                'Shipping_Mode': shipping_mode,
                'Payment_Method': payment_method
            })

        return pd.DataFrame(data)

    def _clean_data(self) -> None:
        """Clean and validate the dataset."""
        if self.df is None:
            return

        # Convert Date to datetime
        self.df['Date'] = pd.to_datetime(self.df['Date'], errors='coerce')

        # Remove rows with invalid dates
        initial_len = len(self.df)
        self.df = self.df.dropna(subset=['Date'])
        if len(self.df) < initial_len:
            print(f"Removed {initial_len - len(self.df)} rows with invalid dates")

        # Ensure numeric columns are correct type
        numeric_cols = ['Quantity', 'Unit_Price', 'Unit_Cost', 'Discount',
                       'Shipping_Cost', 'Revenue', 'Profit', 'Latitude', 'Longitude']
        for col in numeric_cols:
            if col in self.df.columns:
                self.df[col] = pd.to_numeric(self.df[col], errors='coerce')

        # Remove rows with negative revenue or no quantity (losses are kept: they are real)
        self.df = self.df[(self.df['Revenue'] >= 0) & (self.df['Quantity'] > 0)]

        # Fill missing values
        self.df['Discount'] = self.df['Discount'].fillna(0)
        self.df['Shipping_Cost'] = self.df['Shipping_Cost'].fillna(self.df['Shipping_Cost'].median())

        # Add derived columns
        self.df['Year'] = self.df['Date'].dt.year
        self.df['Month'] = self.df['Date'].dt.month
        self.df['Quarter'] = self.df['Date'].dt.quarter
        self.df['DayOfWeek'] = self.df['Date'].dt.dayofweek
        self.df['Profit_Margin'] = (self.df['Profit'] / self.df['Revenue']).replace([np.inf, -np.inf], np.nan)

        print(f"Data cleaned. Final shape: {self.df.shape}")

    def _register_with_duckdb(self) -> None:
        """Register DataFrame with DuckDB for SQL queries."""
        if self.df is not None:
            self.conn.register('sales_data', self.df)
            # Stop queries from reading or writing files and URLs
            self.conn.execute("SET enable_external_access = false")

    def run_query(self, query: str, max_rows: int = 100_000) -> pd.DataFrame:
        """Execute a single read-only SQL query on the data. Raises on error.

        At most ``max_rows`` rows are returned, so an accidental cross join
        cannot use up all the memory.
        """
        statements = duckdb.extract_statements(query)
        if len(statements) != 1 or statements[0].type != duckdb.StatementType.SELECT:
            raise ValueError("Only a single SELECT or WITH (CTE) statement is allowed.")
        with self._lock:
            return self.conn.sql(query).limit(max_rows).df()

    def get_data_profile(self) -> Dict[str, Any]:
        """Generate comprehensive data profile."""
        if self.df is None:
            return {}

        profile = {
            'shape': self.df.shape,
            'columns': list(self.df.columns),
            'dtypes': self.df.dtypes.to_dict(),
            'missing_values': self.df.isnull().sum().to_dict(),
            'numeric_summary': self.df.describe(include=[np.number]).to_dict(),
            'categorical_summary': {},
            'date_range': {
                'min': self.df['Date'].min(),
                'max': self.df['Date'].max()
            },
            'unique_counts': {}
        }

        # Categorical summaries
        cat_cols = self.df.select_dtypes(exclude=[np.number, 'datetime', 'bool']).columns
        for col in cat_cols:
            profile['categorical_summary'][col] = {
                'unique': self.df[col].nunique(),
                'top_values': self.df[col].value_counts().head(10).to_dict()
            }
            profile['unique_counts'][col] = self.df[col].nunique()

        # Data quality checks
        profile['quality_checks'] = {
            'duplicate_rows': int(self.df.duplicated().sum()),
            'negative_revenue': int((self.df['Revenue'] < 0).sum()),
            'negative_profit': int((self.df['Profit'] < 0).sum()),
            'zero_quantity': int((self.df['Quantity'] <= 0).sum()),
            'high_discount': int((self.df['Discount'] > 0.5).sum()),
            'missing_dates': int(self.df['Date'].isnull().sum())
        }

        return profile


def load_sales_data(data_path: str = DEFAULT_DATA_PATH) -> DataLoader:
    """Convenience function to load sales data."""
    loader = DataLoader(data_path)
    loader.load_data()
    return loader