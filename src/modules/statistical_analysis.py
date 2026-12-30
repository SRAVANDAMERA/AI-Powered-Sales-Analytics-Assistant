"""
Statistical testing and forecasting module using SciPy and Statsmodels.
"""
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import normaltest, shapiro, levene, ttest_ind, mannwhitneyu
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.holtwinters import ExponentialSmoothing
import warnings
warnings.filterwarnings('ignore')
from typing import Dict, Any, List, Tuple, Optional


class StatisticalAnalyzer:
    """Perform statistical tests and forecasting on sales data."""

    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        self._prepare_time_series()

    def _prepare_time_series(self) -> None:
        """Prepare time series data for analysis."""
        # Aggregate daily revenue
        days = self.df['Date'].dt.normalize()
        self.daily_revenue = self.df.groupby(days)['Revenue'].sum().asfreq('D', fill_value=0)

        # Monthly aggregation
        self.monthly_revenue = self.df.groupby(self.df['Date'].dt.to_period('M'))['Revenue'].sum()
        self.monthly_revenue.index = self.monthly_revenue.index.to_timestamp()

        # A half-finished last month looks like a sales drop and skews forecasts
        self.partial_month = None
        last_date = self.df['Date'].max()
        if not last_date.is_month_end and len(self.monthly_revenue) > 1:
            self.partial_month = last_date.strftime('%B %Y')
            self.monthly_revenue = self.monthly_revenue.iloc[:-1]

    def test_normality(self, column: str = 'Revenue') -> Dict[str, Any]:
        """Test if a column follows normal distribution."""
        data = self.df[column].dropna()
        # Use Shapiro-Wilk for smaller samples, D'Agostino for larger
        if len(data) <= 5000:
            stat, p = shapiro(data.sample(min(5000, len(data)), random_state=42))
            test = 'Shapiro-Wilk'
        else:
            stat, p = normaltest(data)
            test = 'D\'Agostino-Pearson'

        return {
            'test': test,
            'statistic': float(stat),
            'p_value': float(p),
            'is_normal': bool(p > 0.05),
            'interpretation': 'Data appears normally distributed' if p > 0.05 else 'Data does not follow normal distribution'
        }

    def test_stationarity(self, series: Optional[pd.Series] = None) -> Dict[str, Any]:
        """Augmented Dickey-Fuller test for stationarity."""
        if series is None:
            series = self.monthly_revenue

        result = adfuller(series.dropna())
        return {
            'test': 'Augmented Dickey-Fuller',
            'adf_statistic': float(result[0]),
            'p_value': float(result[1]),
            'critical_values': {k: float(v) for k, v in result[4].items()},
            'is_stationary': bool(result[1] < 0.05),
            'interpretation': 'Time series is stationary' if result[1] < 0.05 else 'Time series is non-stationary'
        }

    def compare_segments(self, segment_col: str = 'Customer_Segment',
                         value_col: str = 'Revenue') -> Dict[str, Any]:
        """Compare revenue across customer segments using statistical tests."""
        segments = self.df[segment_col].unique()
        segment_data = [self.df[self.df[segment_col] == seg][value_col].dropna()
                       for seg in segments]

        # Levene's test for equal variances
        lev_stat, lev_p = levene(*segment_data)

        # ANOVA if normal, Kruskal-Wallis if not
        # Check normality for each segment
        normal_results = {}
        for seg, data in zip(segments, segment_data):
            if len(data) > 3:
                _, p = shapiro(data.sample(min(1000, len(data)), random_state=42))
                normal_results[seg] = p > 0.05

        all_normal = all(normal_results.values())

        if all_normal and len(segments) == 2:
            # Two segments, normal -> t-test
            stat, p = ttest_ind(segment_data[0], segment_data[1], equal_var=(lev_p > 0.05))
            test_used = 'Independent t-test'
        elif all_normal and len(segments) > 2:
            # Multiple segments, normal -> ANOVA
            stat, p = stats.f_oneway(*segment_data)
            test_used = 'One-way ANOVA'
        elif len(segments) == 2:
            # Two segments, non-normal -> Mann-Whitney U
            stat, p = mannwhitneyu(segment_data[0], segment_data[1], alternative='two-sided')
            test_used = 'Mann-Whitney U test'
        else:
            # Multiple segments, non-normal -> Kruskal-Wallis
            stat, p = stats.kruskal(*segment_data)
            test_used = 'Kruskal-Wallis test'

        return {
            'test': test_used,
            'statistic': float(stat),
            'p_value': float(p),
            'levene_test': {'statistic': float(lev_stat), 'p_value': float(lev_p)},
            'segments_tested': list(segments),
            'significant_difference': bool(p < 0.05),
            'interpretation': 'Significant difference found between segments' if p < 0.05 else 'No significant difference between segments'
        }

    def correlation_analysis(self, columns: List[str] = None) -> Dict[str, Any]:
        """Perform correlation analysis on numeric columns."""
        if columns is None:
            columns = ['Quantity', 'Unit_Price', 'Unit_Cost', 'Discount',
                      'Shipping_Cost', 'Revenue', 'Profit', 'Profit_Margin']

        available_cols = [c for c in columns if c in self.df.columns]
        corr_matrix = self.df[available_cols].corr(method='pearson')
        spearman_matrix = self.df[available_cols].corr(method='spearman')

        # Find strong correlations
        strong_correlations = []
        for i in range(len(available_cols)):
            for j in range(i+1, len(available_cols)):
                pearson_r = corr_matrix.iloc[i, j]
                spearman_r = spearman_matrix.iloc[i, j]
                if abs(pearson_r) > 0.5 or abs(spearman_r) > 0.5:
                    strong_correlations.append({
                        'var1': available_cols[i],
                        'var2': available_cols[j],
                        'pearson': float(pearson_r),
                        'spearman': float(spearman_r)
                    })

        return {
            'pearson_matrix': corr_matrix.to_dict(),
            'spearman_matrix': spearman_matrix.to_dict(),
            'strong_correlations': strong_correlations
        }

    def seasonal_decomposition(self, period: int = 12) -> Dict[str, Any]:
        """Perform seasonal decomposition on monthly revenue."""
        try:
            decomposition = seasonal_decompose(
                self.monthly_revenue.dropna(),
                model='additive',
                period=period
            )
            trend_dict = {str(k): v for k, v in decomposition.trend.dropna().to_dict().items()}
            seasonal_dict = {str(k): v for k, v in decomposition.seasonal.dropna().to_dict().items()}
            residual_dict = {str(k): v for k, v in decomposition.resid.dropna().to_dict().items()}
            observed_dict = {str(k): v for k, v in decomposition.observed.dropna().to_dict().items()}
            return {
                'trend': trend_dict,
                'seasonal': seasonal_dict,
                'residual': residual_dict,
                'observed': observed_dict
            }
        except Exception as e:
            return {'error': str(e)}

    def arima_forecast(self, steps: int = 12, order: Tuple[int, int, int] = (1, 1, 1)) -> Dict[str, Any]:
        """ARIMA forecasting on monthly revenue."""
        try:
            # Fit ARIMA model
            model = ARIMA(self.monthly_revenue.dropna(), order=order)
            fitted = model.fit()

            # Forecast
            forecast = fitted.forecast(steps=steps)
            conf_int = fitted.get_forecast(steps=steps).conf_int()

            # Generate future dates
            last_date = self.monthly_revenue.index[-1]
            future_dates = pd.date_range(start=last_date + pd.DateOffset(months=1),
                                        periods=steps, freq='MS')

            # Handle confidence intervals
            if hasattr(conf_int, 'iloc'):
                lower_vals = conf_int.iloc[:, 0].tolist()
                upper_vals = conf_int.iloc[:, 1].tolist()
            else:
                lower_vals = conf_int[:, 0].tolist()
                upper_vals = conf_int[:, 1].tolist()

            return {
                'model_summary': str(fitted.summary()),
                'aic': float(fitted.aic),
                'bic': float(fitted.bic),
                'forecast': dict(zip([d.strftime('%Y-%m') for d in future_dates],
                                   forecast.tolist())),
                'confidence_intervals': {
                    'lower': dict(zip([d.strftime('%Y-%m') for d in future_dates],
                                     lower_vals)),
                    'upper': dict(zip([d.strftime('%Y-%m') for d in future_dates],
                                     upper_vals))
                },
                'order': order
            }
        except Exception as e:
            return {'error': str(e)}

    def holt_winters_forecast(self, steps: int = 12,
                               seasonal_periods: int = 12) -> Dict[str, Any]:
        """Holt-Winters exponential smoothing forecast."""
        try:
            model = ExponentialSmoothing(
                self.monthly_revenue.dropna(),
                seasonal_periods=seasonal_periods,
                trend='add',
                seasonal='add'
            )
            fitted = model.fit()

            forecast = fitted.forecast(steps)
            last_date = self.monthly_revenue.index[-1]
            future_dates = pd.date_range(start=last_date + pd.DateOffset(months=1),
                                        periods=steps, freq='MS')

            return {
                'model_summary': str(fitted.summary()),
                'aic': float(fitted.aic),
                'forecast': dict(zip([d.strftime('%Y-%m') for d in future_dates],
                                   forecast.tolist())),
                'params': {
                    'smoothing_level': float(fitted.params['smoothing_level']),
                    'smoothing_trend': float(fitted.params['smoothing_trend']),
                    'smoothing_seasonal': float(fitted.params['smoothing_seasonal'])
                }
            }
        except Exception as e:
            return {'error': str(e)}

    def detect_outliers(self, column: str = 'Revenue', method: str = 'iqr') -> Dict[str, Any]:
        """Detect outliers in a column."""
        data = self.df[column].dropna()

        if method == 'iqr':
            Q1 = data.quantile(0.25)
            Q3 = data.quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR
            outliers = self.df[(self.df[column] < lower) | (self.df[column] > upper)]
        elif method == 'zscore':
            z_scores = np.abs((data - data.mean()) / data.std())
            outliers = self.df[z_scores > 3]
            lower = data.mean() - 3 * data.std()
            upper = data.mean() + 3 * data.std()
        else:
            return {'error': 'Method must be "iqr" or "zscore"'}

        return {
            'method': method,
            'lower_bound': float(lower),
            'upper_bound': float(upper),
            'outlier_count': len(outliers),
            'outlier_percentage': float(len(outliers) / len(self.df) * 100),
            'outliers': outliers[['Date', 'Order_ID', column, 'Product_Category', 'Country']].to_dict('records')
        }

    def run_all_tests(self) -> Dict[str, Any]:
        """Run all statistical tests and return comprehensive results."""
        return {
            'normality_revenue': self.test_normality('Revenue'),
            'normality_profit': self.test_normality('Profit'),
            'stationarity': self.test_stationarity(),
            'segment_comparison': self.compare_segments(),
            'correlation': self.correlation_analysis(),
            'seasonal_decomposition': self.seasonal_decomposition(),
            'outliers_revenue_iqr': self.detect_outliers('Revenue', 'iqr'),
            'outliers_profit_iqr': self.detect_outliers('Profit', 'iqr'),
            'arima_forecast': self.arima_forecast(),
            'holt_winters_forecast': self.holt_winters_forecast()
        }