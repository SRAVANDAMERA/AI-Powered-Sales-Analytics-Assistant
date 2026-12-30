"""
AI-powered business explanations using Gemini API with prompt engineering
and rule-based fallback for sales analytics insights.
"""
import os
import json
from google import genai
from google.genai import types
from typing import Dict, Any, Optional
import pandas as pd
from dotenv import load_dotenv
import warnings
warnings.filterwarnings('ignore')

# Load environment variables
load_dotenv()


class AIExplainer:
    """Generate business-friendly explanations using Gemini API with fallback."""

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv('GEMINI_API_KEY')
        self.client = None
        self.model_name = os.getenv('GEMINI_MODEL', 'gemini-3.5-flash-lite')
        self.use_ai = False
        self.last_error = None
        self._initialize_gemini()

    def _initialize_gemini(self) -> None:
        """Initialize Gemini API if key is available."""
        # The placeholder copied from .env.example is not a real key
        if not self.api_key or self.api_key.strip().startswith('your_'):
            print("No Gemini API key found. Using rule-based fallback.")
            return
        try:
            # A client per key, so one user's key is never used for another
            self.client = genai.Client(
                api_key=self.api_key.strip(),
                http_options=types.HttpOptions(timeout=60_000),
            )
            self.use_ai = True
            print("Gemini API initialized successfully")
        except Exception as e:
            print(f"Failed to initialize Gemini API: {e}")

    def explain_executive_summary(self, context: Dict[str, Any]) -> str:
        """Summarise business performance for executives."""
        prompt = f"""
You are a senior business analyst. Using only the figures below, write a short
executive summary (3 paragraphs): performance, what drives it, and what to do next.
Do not invent numbers.

{json.dumps(context, indent=2, default=str)}
"""
        return self._generate_explanation(prompt, 'executive', context)

    def explain_data_profile(self, profile: Dict[str, Any]) -> str:
        """Explain data profile in business terms."""
        prompt = self._build_profile_prompt(profile)
        return self._generate_explanation(prompt, 'profile', profile)

    def explain_statistical_results(self, stats_results: Dict[str, Any]) -> str:
        """Explain statistical test results in business terms."""
        prompt = self._build_stats_prompt(stats_results)
        return self._generate_explanation(prompt, 'statistics', stats_results)

    def explain_ml_results(self, ml_results: Dict[str, Any],
                          feature_importance: Dict[str, float]) -> str:
        """Explain ML model results in business terms."""
        prompt = self._build_ml_prompt(ml_results, feature_importance)
        return self._generate_explanation(prompt, 'ml', {**ml_results, 'features': feature_importance})

    def explain_forecast(self, forecast_results: Dict[str, Any]) -> str:
        """Explain forecasting results in business terms."""
        prompt = self._build_forecast_prompt(forecast_results)
        return self._generate_explanation(prompt, 'forecast', forecast_results)

    def explain_outliers(self, outlier_results: Dict[str, Any]) -> str:
        """Explain outlier detection results in business terms."""
        prompt = self._build_outlier_prompt(outlier_results)
        return self._generate_explanation(prompt, 'outliers', outlier_results)

    def answer_question(self, question: str, context: Dict[str, Any]) -> str:
        """Answer a business question about the data using AI."""
        prompt = self._build_qa_prompt(question, context)
        context = {**context, 'question': question.strip()}
        return self._generate_explanation(prompt, 'qa', context)

    def _generate_explanation(self, prompt: str, explanation_type: str,
                              data: Dict[str, Any]) -> str:
        """Generate explanation using AI or fallback."""
        self.last_error = None
        if self.use_ai and self.client:
            try:
                response = self.client.models.generate_content(model=self.model_name, contents=prompt)
                if not response.text:
                    raise ValueError("Gemini returned an empty answer")
                return response.text
            except Exception as e:
                print(f"AI generation failed: {e}. Using fallback.")
                self.last_error = str(e)[:300]
        return self._fallback_explanation(explanation_type, data)

    def _compact(self, value: Any) -> Any:
        """Drop large fields that would bloat a prompt."""
        skip = {'outliers', 'model_summary', 'pearson_matrix', 'spearman_matrix',
                'observed', 'residual'}
        if isinstance(value, dict):
            return {k: self._compact(v) for k, v in value.items() if k not in skip}
        return value

    def _build_profile_prompt(self, profile: Dict[str, Any]) -> str:
        """Build prompt for data profile explanation."""
        shape = profile.get('shape', (0, 0))
        date_range = profile.get('date_range', {})
        quality = profile.get('quality_checks', {})

        return f"""
You are a senior business analyst explaining a sales dataset to executives.

Dataset Overview:
- {shape[0]:,} transactions across {shape[1]} attributes
- Date range: {date_range.get('min', 'N/A')} to {date_range.get('max', 'N/A')}
- Data quality issues found:
  * Duplicate rows: {quality.get('duplicate_rows', 0)}
  * Negative revenue records: {quality.get('negative_revenue', 0)}
  * Negative profit records: {quality.get('negative_profit', 0)}
  * High discount (>50%): {quality.get('high_discount', 0)}

Key Categories:
{self._format_categorical(profile.get('categorical_summary', {}))}

Write a concise executive summary (3-4 paragraphs) covering:
1. What this dataset represents and its business value
2. Data quality assessment and any concerns
3. Key segments and categories for analysis
4. Recommended next steps for analysis

Use professional business language. No technical jargon.
"""

    def _build_stats_prompt(self, stats: Dict[str, Any]) -> str:
        """Build prompt for statistical results explanation."""
        # Leave out bulky raw data (every outlier row, full model printouts)
        stats = self._compact(stats)
        return f"""
You are a senior business analyst explaining statistical findings to executives.

Statistical Test Results:
{json.dumps(stats, indent=2, default=str)}

Write a concise business explanation (3-4 paragraphs) covering:
1. What each key test tells us about the business
2. Whether differences between segments are statistically significant
3. Key correlations that drive revenue/profit
4. Seasonal patterns and trends
5. Actionable insights for business strategy

Focus on business implications, not statistical methodology. Use plain language.
"""

    def _build_ml_prompt(self, ml_results: Dict[str, Any],
                        feature_importance: Dict[str, float]) -> str:
        """Build prompt for ML results explanation."""
        top_features = dict(list(feature_importance.items())[:10])

        return f"""
You are a senior business analyst explaining a machine learning model to executives.

Model Performance:
- R² Score: {ml_results.get('r2', 'N/A'):.3f}
- RMSE: ${ml_results.get('rmse', 'N/A'):,.2f}
- MAE: ${ml_results.get('mae', 'N/A'):,.2f}
- Model Type: {ml_results.get('model_type', 'N/A')}

Top 10 Features Driving Predictions:
{json.dumps(top_features, indent=2)}

Stability Check: {ml_results.get('stability', 'N/A')} (R² std: {ml_results.get('std_r2', 'N/A'):.4f})

Write a concise business explanation (3-4 paragraphs) covering:
1. How well the model predicts revenue and what that means for forecasting
2. Which factors most influence sales (from feature importance)
3. Model reliability and stability
4. How the business can use this model for decision-making

Use business language, avoid ML jargon.
"""

    def _build_forecast_prompt(self, forecast: Dict[str, Any]) -> str:
        """Build prompt for forecast explanation."""
        forecast = self._compact(forecast)
        return f"""
You are a senior business analyst explaining sales forecasts to executives.

Forecast Results:
{json.dumps(forecast, indent=2, default=str)}

Write a concise business explanation (3-4 paragraphs) covering:
1. Expected revenue trend for the next 12 months
2. Confidence in the forecast (based on model fit)
3. Seasonal patterns to expect
4. Strategic recommendations based on the forecast

Focus on actionable business insights. Use plain language.
"""

    def _build_outlier_prompt(self, outliers: Dict[str, Any]) -> str:
        """Build prompt for outlier explanation."""
        return f"""
You are a senior business analyst explaining outlier transactions to executives.

Outlier Detection Results:
- Method: {outliers.get('method', 'N/A')}
- Outliers found: {outliers.get('outlier_count', 0)} ({outliers.get('outlier_percentage', 0):.2f}% of data)
- Bounds: ${outliers.get('lower_bound', 0):,.2f} to ${outliers.get('upper_bound', 0):,.2f}

Write a concise business explanation (2-3 paragraphs) covering:
1. What these outliers represent (potential fraud, data errors, or exceptional sales)
2. Whether they should be investigated or are expected
3. Recommended actions

Use business language.
"""

    def _build_qa_prompt(self, question: str, context: Dict[str, Any]) -> str:
        """Build prompt for Q&A."""
        return f"""
You are a senior business analyst answering a business question about sales data.

Question: {question}

Data Context:
{json.dumps(context, indent=2, default=str)}

Answer the question in 2-3 paragraphs with specific numbers from the data.
Be direct and actionable.
"""

    def _fallback_explanation(self, explanation_type: str, data: Dict[str, Any]) -> str:
        """Rule-based summaries built from the computed results (no API needed)."""
        fallbacks = {
            'profile': self._fallback_profile,
            'statistics': self._fallback_statistics,
            'ml': self._fallback_ml,
            'forecast': self._fallback_forecast,
            'outliers': self._fallback_outliers,
            'executive': self._fallback_executive,
            'qa': self._fallback_qa
        }
        return fallbacks[explanation_type](data)

    def _fallback_profile(self, profile: Dict[str, Any]) -> str:
        rows, cols = profile['shape']
        dates = profile['date_range']
        quality = profile['quality_checks']
        cats = profile['categorical_summary']
        lines = [
            "**Data Profile Summary (Rule-Based)**",
            f"The dataset has **{rows:,} transactions** and {cols} columns, from "
            f"{dates['min']:%d %b %Y} to {dates['max']:%d %b %Y}.",
        ]
        for col in ['Country', 'Product_Category', 'Customer_Segment']:
            if col in cats:
                lines.append(f"- {col.replace('_', ' ')}: {cats[col]['unique']} distinct values")
        lines.append(
            f"\nQuality checks: {quality['duplicate_rows']:,} duplicate rows, "
            f"{quality['negative_profit']:,} loss-making transactions, "
            f"{quality['high_discount']:,} discounts above 50%."
        )
        return "\n\n".join(lines[:2]) + "\n\n" + "\n".join(lines[2:])

    def _fallback_statistics(self, r: Dict[str, Any]) -> str:
        normal = r['normality_revenue']['is_normal']
        seg = r['segment_comparison']
        stationary = r['stationarity']['is_stationary']
        outliers = r['outliers_revenue_iqr']
        return "\n".join([
            "**Statistical Analysis Summary (Rule-Based)**",
            "",
            f"- **Revenue distribution:** {'close to normal' if normal else 'not normal'}.",
            f"- **Customer segments:** {'revenue differs significantly' if seg['significant_difference'] else 'no significant revenue difference'}"
            f" (p = {seg['p_value']:.3f}).",
            f"- **Monthly revenue:** {'stationary (no strong drift over time)' if stationary else 'non-stationary (it drifts over time)'}"
            f" (p {'< 0.001' if r['stationarity']['p_value'] < 0.001 else '= %.3f' % r['stationarity']['p_value']}).",
            f"- **Unusual transactions:** {outliers['outlier_count']:,} "
            f"({outliers['outlier_percentage']:.1f}%) fall outside the usual revenue range.",
        ])

    def _fallback_ml(self, r: Dict[str, Any]) -> str:
        names = {'rf': 'Random Forest', 'gb': 'Gradient Boosting', 'ridge': 'Ridge Regression'}
        top = ', '.join(f.replace('_encoded', '').replace('_', ' ') for f in list(r['features'])[:3])
        return "\n".join([
            "**Machine Learning Model Summary (Rule-Based)**",
            "",
            f"- **Model:** {names.get(r.get('model_type'), 'Model')} predicting {r.get('target', 'Revenue')}.",
            f"- **Fit:** explains {r['r2']:.1%} of the variation in unseen data.",
            f"- **Typical error:** ${r['mae']:,.0f} per transaction.",
            f"- **Strongest drivers:** {top}.",
            f"- **Stability across runs:** {r.get('stability', 'N/A')}.",
        ])

    def _fallback_forecast(self, forecasts: Dict[str, Any]) -> str:
        lines = ["**Sales Forecast Summary (Rule-Based)**", ""]
        for name, result in forecasts.items():
            values = result.get('forecast')
            label = 'ARIMA' if name == 'arima' else 'Holt-Winters'
            if not values:
                lines.append(f"- **{label}:** no forecast ({result.get('error', 'unknown error')}).")
                continue
            peak = max(values, key=values.get)
            average = sum(values.values()) / len(values)
            lines.append(
                f"- **{label}:** averages ${average:,.0f} a month over {len(values)} months, "
                f"highest in {pd.to_datetime(peak):%B %Y} (${values[peak]:,.0f})."
            )
        lines.append("\nForecasts grow less certain further out. Compare them with actual sales each month.")
        return "\n".join(lines)

    def _fallback_outliers(self, r: Dict[str, Any]) -> str:
        return (f"**Outlier Analysis Summary (Rule-Based)**\n\n"
                f"{r.get('outlier_count', 0):,} transactions ({r.get('outlier_percentage', 0):.1f}%) "
                f"fall outside the usual range. Review the largest ones before treating them as errors.")

    def _fallback_executive(self, c: Dict[str, Any]) -> str:
        margin = c['total_profit'] / c['total_revenue']
        tiers = c['discount_tiers']
        return "\n".join([
            "**Executive Summary (Rule-Based)**",
            "",
            f"- **Performance:** ${c['total_revenue']:,.0f} revenue and ${c['total_profit']:,.0f} profit "
            f"({margin:.1%} margin) across {c['total_orders']:,} orders, "
            f"{c['date_range']['min']} to {c['date_range']['max']}.",
            f"- **Leaders:** {c['top_category']} (category), {c['top_country']} (country) and "
            f"{c['top_segment']} (segment) bring the most revenue.",
            f"- **Losses:** {c['loss_share']:.1%} of transactions lose money.",
            f"- **Discounts:** average margin is {tiers[0]['margin']:.1%} for '{tiers[0]['tier']}' "
            f"and {tiers[-1]['margin']:.1%} for '{tiers[-1]['tier']}'.",
            "",
            "**Suggested next step:** review the largest discounts first.",
        ])

    def _fallback_qa(self, c: Dict[str, Any]) -> str:
        """Answer the built-in sample questions from the data, without an API."""
        question = c.get('question', '')
        rows = []
        if question == "Which product category generates the most profit?":
            ranked = sorted(c['by_category'], key=lambda r: -r['profit'])
            rows = [f"**{ranked[0]['name']}** generates the most profit.", ""]
            rows += [f"- {r['name']}: ${r['profit']:,.0f} profit on ${r['revenue']:,.0f} revenue" for r in ranked]
        elif question == "What is the revenue trend by quarter?":
            rows = ["Revenue for the last 8 complete quarters:", ""]
            rows += [f"- {r['name']}: ${r['revenue']:,.0f}" for r in c['by_quarter'][-8:]]
        elif question == "Which customer segment has the highest average order value?":
            ranked = sorted(c['by_segment'], key=lambda r: -r['order_value'])
            rows = [f"**{ranked[0]['name']}** has the highest average order value.", ""]
            rows += [f"- {r['name']}: ${r['order_value']:,.2f} per order" for r in ranked]
        elif question == "How does discount affect profit margins?":
            rows = ["Average profit margin per transaction by discount level:", ""]
            rows += [f"- {r['tier']}: {r['margin']:.1%} ({r['transactions']:,} transactions)" for r in c['discount_tiers']]
        elif question == "What are the top 5 countries by revenue?":
            rows = ["Top 5 countries by revenue:", ""]
            rows += [f"{i}. {r['name']}: ${r['revenue']:,.0f}" for i, r in enumerate(c['by_country'][:5], 1)]
        elif question == "Is there a seasonal pattern in sales?":
            months = c['by_calendar_month']
            high = max(months, key=lambda r: r['average'])
            low = min(months, key=lambda r: r['average'])
            rows = [f"On average **{high['name']}** is the strongest month (${high['average']:,.0f}) and "
                    f"**{low['name']}** the weakest (${low['average']:,.0f}), a gap of "
                    f"{high['average'] / low['average'] - 1:.0%}.", ""]
            rows += [f"- {r['name']}: ${r['average']:,.0f}" for r in months]
        elif question == "Which shipping mode is most profitable?":
            ranked = sorted(c['by_shipping'], key=lambda r: -r['profit'])
            rows = [f"**{ranked[0]['name']}** earns the most total profit.", ""]
            rows += [f"- {r['name']}: ${r['profit']:,.0f} profit" for r in ranked]
        elif question == "What's the correlation between quantity and revenue?":
            r = c['quantity_revenue_correlation']
            strength = 'strong' if abs(r) >= 0.7 else 'moderate' if abs(r) >= 0.4 else 'weak'
            rows = [f"Quantity and revenue have a **{strength} positive correlation** (Pearson r = {r:.2f}). "
                    "Larger quantities go with higher revenue, and price and discount explain much of the rest."]
        if rows:
            return "\n".join(rows)

        return ("Your own questions need a Gemini API key (add it under **Settings & Info**). "
                "The sample questions work without one. Headline figures:\n\n"
                f"- Total revenue: ${c['total_revenue']:,.0f}; total profit: ${c['total_profit']:,.0f}\n"
                f"- Top category: {c['top_category']}; top country: {c['top_country']}; "
                f"top segment: {c['top_segment']}\n"
                f"- Average discount: {c['avg_discount']:.1%}")

    def _format_categorical(self, cat_summary: Dict) -> str:
        """Format categorical summary for prompt."""
        lines = []
        for col, info in list(cat_summary.items())[:8]:
            lines.append(f"- {col}: {info.get('unique', 0)} unique values")
        return '\n'.join(lines)


def create_explainer(api_key: Optional[str] = None) -> AIExplainer:
    """Factory function to create AI explainer."""
    return AIExplainer(api_key)