"""
AI-Powered Sales Analytics Assistant - Streamlit Application
Main entry point for the sales analytics dashboard.
"""
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent))

from modules.data_loader import DataLoader, load_sales_data
from modules.statistical_analysis import StatisticalAnalyzer
from modules.ml_model import train_sales_model
from modules.ai_explainer import AIExplainer, create_explainer

# Page configuration
st.set_page_config(
    page_title="AI-Powered Sales Analytics Assistant",
    
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS
# Text colours are inherited from the active Streamlit theme, and surfaces use
# translucent tints. That way Light, Dark and System all work without having to
# detect the theme (the OS theme and the app theme can differ).
st.markdown("""
<style>
    :root {
        --accent: #6366f1;
        --accent-gradient: linear-gradient(135deg, #4f46e5 0%, #6d28d9 100%);
        --surface: rgba(128, 128, 128, 0.07);
        --surface-hover: rgba(99, 102, 241, 0.12);
        --border: rgba(128, 128, 128, 0.28);
    }

    [data-testid="stSidebar"], [data-testid="collapsedControl"] { display: none !important; }
    [data-testid="stMainBlockContainer"] { padding-top: 3.5rem; max-width: 1500px; }

    .main-header {
        font-size: 2.3rem; font-weight: 700; letter-spacing: -0.02em;
        line-height: 1.25; margin-bottom: 0.25rem; color: inherit;
    }
    .sub-header { font-size: 1.05rem; opacity: 0.8; margin-bottom: 1rem; }

    /* KPI cards: white on a dark gradient, readable in both themes */
    .kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 1rem; }
    .metric-card {
        background: var(--accent-gradient); color: #ffffff;
        padding: 1.25rem 1.4rem; border-radius: 12px;
        box-shadow: 0 4px 10px rgba(0, 0, 0, 0.18);
    }
    .metric-value { font-size: 1.75rem; font-weight: 700; line-height: 1.2; }
    .metric-label { font-size: 0.9rem; font-weight: 500; }

    /* Tabs */
    .stTabs [role="tablist"] { gap: 8px; flex-wrap: wrap; }
    .stTabs [role="tab"] {
        height: auto; padding: 0.55rem 1rem; border-radius: 8px;
        background: var(--surface); border: 1px solid var(--border);
    }
    .stTabs [role="tab"] p { font-weight: 500; }
    .stTabs [role="tab"]:hover { background: var(--surface-hover); border-color: var(--accent); }
    .stTabs [role="tab"][aria-selected="true"] { background: var(--accent-gradient); border-color: transparent; }
    .stTabs [role="tab"][aria-selected="true"] p { color: #ffffff; }
    /* the pill already marks the selected tab, so hide the underline */
    .stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"],
    .stTabs .react-aria-SelectionIndicator { display: none; }

    /* Buttons */
    [data-testid="stBaseButton-primary"] {
        background: var(--accent-gradient); border: none; color: #ffffff;
    }
    [data-testid="stBaseButton-primary"] p { color: #ffffff; font-weight: 600; }
    [data-testid="stBaseButton-primary"]:hover { filter: brightness(1.12); color: #ffffff; }

    /* Metric tiles */
    [data-testid="stMetric"] {
        background: var(--surface); border: 1px solid var(--border);
        border-radius: 10px; padding: 0.9rem 1.1rem;
    }
    [data-testid="stMetricValue"] { font-size: 1.6rem; font-weight: 700; }

    [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {
        color: inherit; opacity: 0.9;
    }

    /* AI explanation panels */
    [class*="st-key-insight"] {
        background: var(--surface); border: 1px solid var(--border);
        border-left: 4px solid var(--accent); border-radius: 10px;
        padding: 1.1rem 1.4rem;
    }
    [class*="st-key-insight"] p, [class*="st-key-insight"] li { line-height: 1.7; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_data():
    """Load and cache the sales data."""
    loader = load_sales_data()
    return loader


@st.cache_resource
def get_analyzer(_loader):
    """Create and cache statistical analyzer."""
    return StatisticalAnalyzer(_loader.df)


@st.cache_data(show_spinner=False)
def get_profile(_loader, data_key: str):
    """Profile the data once instead of on every click."""
    return _loader.get_data_profile()


@st.cache_data(show_spinner=False)
def get_business_context(_loader, _analyzer, data_key: str):
    """Aggregated figures used by the executive summary and Q&A."""
    df = _loader.df

    def breakdown(column):
        g = df.groupby(column).agg(revenue=('Revenue', 'sum'), profit=('Profit', 'sum'),
                                   orders=('Order_ID', 'nunique'))
        g['order_value'] = g['revenue'] / g['orders']
        g = g.sort_values('revenue', ascending=False)
        return [{'name': str(name), **{k: float(v) for k, v in row.items()}}
                for name, row in g.iterrows()]

    tiers = pd.cut(df['Discount'], [-1, 0, 0.1, 0.2, 0.3, 1],
                   labels=['No discount', '0-10%', '10-20%', '20-30%', 'Over 30%'])
    tier_stats = df.groupby(tiers, observed=True)['Profit_Margin'].agg(['mean', 'count'])

    # Complete months only, so a half month does not look like a slump
    monthly = _analyzer.monthly_revenue
    quarters = monthly.groupby(monthly.index.to_period('Q')).agg(['sum', 'count'])
    calendar = monthly.groupby(monthly.index.month).mean()

    by_category, by_country = breakdown('Product_Category'), breakdown('Country')
    by_segment = breakdown('Customer_Segment')
    return {
        'total_revenue': float(df['Revenue'].sum()),
        'total_profit': float(df['Profit'].sum()),
        'total_orders': int(df['Order_ID'].nunique()),
        'unique_customers': int(df['Customer_ID'].nunique()),
        'date_range': {'min': df['Date'].min().strftime('%Y-%m-%d'),
                       'max': df['Date'].max().strftime('%Y-%m-%d')},
        'top_category': by_category[0]['name'],
        'top_country': by_country[0]['name'],
        'top_segment': by_segment[0]['name'],
        'avg_discount': float(df['Discount'].mean()),
        'loss_share': float((df['Profit'] < 0).mean()),
        'by_category': by_category,
        'by_country': by_country,
        'by_segment': by_segment,
        'by_shipping': breakdown('Shipping_Mode'),
        'by_quarter': [{'name': f"Q{p.quarter} {p.year}", 'revenue': float(r['sum'])}
                       for p, r in quarters.iterrows() if r['count'] == 3],
        'by_calendar_month': [{'name': pd.Timestamp(2000, m, 1).strftime('%B'), 'average': float(v)}
                              for m, v in calendar.items()],
        'discount_tiers': [{'tier': str(t), 'margin': float(r['mean']), 'transactions': int(r['count'])}
                           for t, r in tier_stats.iterrows()],
        'quantity_revenue_correlation': float(df['Quantity'].corr(df['Revenue'])),
    }


def data_key(loader: DataLoader) -> str:
    return f"{loader.data_path}-{len(loader.df)}"


def run_insight(name: str, explainer: AIExplainer, make):
    """Generate an explanation and keep it, so it survives later clicks."""
    with st.spinner("Generating explanation..."):
        text = make()
    st.session_state[f'saved_{name}'] = (text, explainer.last_error)


def show_saved_insight(name: str):
    if f'saved_{name}' in st.session_state:
        show_insight(*st.session_state[f'saved_{name}'], name)


def forget_insight(name: str):
    """Drop an explanation once the results it describes have changed."""
    st.session_state.pop(f'saved_{name}', None)


def get_explainer():
    """Create the AI explainer once per session and per entered API key."""
    api_key = st.session_state.get('api_key_input') or None
    if 'explainer' not in st.session_state or st.session_state.get('explainer_key') != api_key:
        st.session_state['explainer'] = create_explainer(api_key)
        st.session_state['explainer_key'] = api_key
    return st.session_state['explainer']


def show_insight(text: str, error, name: str):
    """Render an explanation as Markdown inside a styled panel."""
    if error:
        st.warning(f"Gemini request failed, showing the built-in summary instead. Details: {error}")
    with st.container(key=f"insight_{name}"):
        # Escape $ so money amounts are not rendered as LaTeX
        st.markdown(text.replace('\\$', '$').replace('$', '\\$'))


def show_chart(fig):
    """Render a Plotly chart inside a bordered card."""
    with st.container(border=True):
        st.plotly_chart(fig, width="stretch")


def show_money_table(df: pd.DataFrame):
    """Table with every column after the first shown as dollars."""
    config = {c: st.column_config.NumberColumn(format="dollar") for c in df.columns[1:]}
    st.dataframe(df, width="stretch", hide_index=True, column_config=config)


def render_header():
    """Render the main header."""
    st.markdown('<div class="main-header">📊 AI-Powered Sales Analytics Assistant</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Global Retail Sales Analytics • Statistical Analysis • ML Forecasting • AI Insights</div>', unsafe_allow_html=True)


def render_kpi_cards(loader: DataLoader):
    """Render KPI metric cards."""
    df = loader.df

    total_revenue = df['Revenue'].sum()
    total_profit = df['Profit'].sum()
    avg_margin = (total_profit / total_revenue * 100) if total_revenue > 0 else 0
    kpis = [
        (f"${total_revenue:,.0f}", "Total Revenue"),
        (f"${total_profit:,.0f}", "Total Profit"),
        (f"{avg_margin:.1f}%", "Avg Profit Margin"),
        (f"{df['Order_ID'].nunique():,}", "Total Orders"),
        (f"{df['Customer_ID'].nunique():,}", "Unique Customers"),
    ]
    cards = ''.join(
        f'<div class="metric-card"><div class="metric-value">{value}</div>'
        f'<div class="metric-label">{label}</div></div>'
        for value, label in kpis
    )
    st.markdown(f'<div class="kpi-grid">{cards}</div>', unsafe_allow_html=True)


def render_overview_tab(loader: DataLoader, analyzer: StatisticalAnalyzer, explainer: AIExplainer):
    """Render the overview/dashboard tab."""
    st.subheader("📈 Executive Dashboard")

    df = loader.df

    # Revenue trend
    col1, col2 = st.columns([2, 1])

    with col1:
        daily_rev = df.groupby(df['Date'].dt.normalize())['Revenue'].sum().asfreq('D', fill_value=0)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=daily_rev.index, y=daily_rev.values, name='Daily',
                                 line=dict(color='rgba(99, 102, 241, 0.35)', width=1)))
        fig.add_trace(go.Scatter(x=daily_rev.index, y=daily_rev.rolling(30, min_periods=1).mean().values,
                                 name='30-day average', line=dict(color='#f59e0b', width=2.5)))
        fig.update_layout(title='Daily Revenue Trend', height=400, hovermode='x unified',
                          legend=dict(orientation='h', y=-0.15))
        show_chart(fig)

    with col2:
        # Revenue by category
        cat_rev = df.groupby('Product_Category')['Revenue'].sum().reset_index()
        fig = px.pie(cat_rev, values='Revenue', names='Product_Category',
                    title='Revenue by Category', hole=0.4, height=400,
                    color_discrete_sequence=px.colors.qualitative.Safe)
        show_chart(fig)

    # Second row
    col3, col4 = st.columns(2)

    with col3:
        # Monthly revenue with trend
        monthly = df.groupby(df['Date'].dt.to_period('M'))['Revenue'].sum().reset_index()
        monthly['Date'] = monthly['Date'].dt.to_timestamp()
        month_title = 'Monthly Revenue'
        if analyzer.partial_month:
            month_title += f' ({analyzer.partial_month} is partial)'
        fig = px.bar(monthly, x='Date', y='Revenue', title=month_title,
                    template='plotly_white', height=350)
        fig.update_traces(marker_color='#764ba2')
        show_chart(fig)

    with col4:
        # Top countries
        country_rev = df.groupby('Country')['Revenue'].sum().sort_values(ascending=True).tail(10).reset_index()
        fig = px.bar(country_rev, x='Revenue', y='Country', orientation='h',
                    title='Revenue by Country', template='plotly_white', height=350)
        fig.update_traces(marker_color='#667eea')
        show_chart(fig)

    # AI Insights
    st.subheader("🤖 AI-Powered Insights")
    if st.button("Generate Executive Summary", type="primary"):
        context = get_business_context(loader, analyzer, data_key(loader))
        run_insight('overview', explainer, lambda: explainer.explain_executive_summary(context))
    show_saved_insight('overview')


def render_data_profile_tab(loader: DataLoader, explainer: AIExplainer):
    """Render data profiling tab."""
    st.subheader("🔍 Data Profile & Quality")

    profile = get_profile(loader, data_key(loader))

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Total Rows", f"{profile['shape'][0]:,}")
        st.metric("Total Columns", profile['shape'][1])
        st.metric("Date Range", f"{profile['date_range']['min'].strftime('%Y-%m-%d')} to {profile['date_range']['max'].strftime('%Y-%m-%d')}")

    with col2:
        st.write("**Data Quality Checks**")
        quality = profile['quality_checks']
        for check, value in quality.items():
            if value > 0:
                st.warning(f"⚠️ {check.replace('_', ' ').title()}: {value:,}")
            else:
                st.success(f"✅ {check.replace('_', ' ').title()}: {value:,}")

    # Column info
    st.write("**Column Details**")
    col_info = pd.DataFrame({
        'Column': profile['columns'],
        'Type': [str(profile['dtypes'][c]) for c in profile['columns']],
        'Missing': [profile['missing_values'][c] for c in profile['columns']],
        'Unique': [str(loader.df[c].nunique()) for c in profile['columns']]
    })
    st.dataframe(col_info, width="stretch", hide_index=True)

    # Categorical distributions
    st.write("**Key Categorical Distributions**")
    cat_cols = ['Product_Category', 'Customer_Segment', 'Country', 'Order_Priority', 'Shipping_Mode']
    tabs = st.tabs(cat_cols)

    for tab, col in zip(tabs, cat_cols):
        with tab:
            if col in loader.df.columns:
                vc = loader.df[col].value_counts().reset_index()
                vc.columns = [col, 'Count']
                fig = px.bar(vc.head(15), x=col, y='Count', title=f'{col} Distribution')
                show_chart(fig)

    # AI Explanation
    if st.button("Explain Data Profile", key="explain_profile"):
        run_insight('profile', explainer, lambda: explainer.explain_data_profile(profile))
    show_saved_insight('profile')


def render_statistics_tab(analyzer: StatisticalAnalyzer, explainer: AIExplainer):
    """Render statistical analysis tab."""
    st.subheader("📐 Statistical Analysis")

    if analyzer.partial_month:
        st.caption(f"{analyzer.partial_month} is incomplete in the data, so it is left out of the monthly time series.")

    # Run all tests
    if st.button("Run Statistical Tests", type="primary"):
        with st.spinner("Running statistical tests..."):
            results = analyzer.run_all_tests()
            st.session_state['stats_results'] = results
            forget_insight('stats')

    if 'stats_results' in st.session_state:
        results = st.session_state['stats_results']

        # Normality tests
        st.write("**Distribution Tests**")
        col1, col2 = st.columns(2)
        for col, key in zip([col1, col2], ['normality_revenue', 'normality_profit']):
            with col:
                r = results[key]
                if r.get('is_normal'):
                    st.success(f"{r['test']}: Normal (p={r['p_value']:.4f})")
                else:
                    st.warning(f"{r['test']}: Non-normal (p={r['p_value']:.4f})")

        # Stationarity
        st.write("**Time Series Stationarity**")
        stat = results['stationarity']
        if stat.get('is_stationary'):
            st.success(f"ADF Test: Stationary (p={stat['p_value']:.4f})")
        else:
            st.warning(f"ADF Test: Non-stationary (p={stat['p_value']:.4f}) - Differencing needed")

        # Segment comparison
        st.write("**Segment Comparison**")
        seg = results['segment_comparison']
        if seg.get('significant_difference'):
            st.success(f"{seg['test']}: Significant differences between segments (p={seg['p_value']:.4f})")
        else:
            st.info(f"{seg['test']}: No significant differences (p={seg['p_value']:.4f})")

        # Correlations
        st.write("**Strong Correlations**")
        corr = results['correlation']
        strong = corr.get('strong_correlations', [])
        if strong:
            corr_df = pd.DataFrame(strong)
            st.dataframe(corr_df, width="stretch", hide_index=True)
        else:
            st.info("No strong correlations (|r| > 0.5) found")

        # Seasonal decomposition
        st.write("**Seasonal Decomposition**")
        decomp = results['seasonal_decomposition']
        if 'trend' in decomp:
            fig = make_subplots(rows=3, cols=1, subplot_titles=['Trend', 'Seasonal', 'Residual'])
            dates = list(decomp['trend'].keys())
            fig.add_trace(go.Scatter(x=dates, y=list(decomp['trend'].values()), name='Trend'), row=1, col=1)
            fig.add_trace(go.Scatter(x=dates, y=list(decomp['seasonal'].values()), name='Seasonal'), row=2, col=1)
            fig.add_trace(go.Scatter(x=dates, y=list(decomp['residual'].values()), name='Residual'), row=3, col=1)
            fig.update_layout(height=600, showlegend=False, template='plotly_white')
            show_chart(fig)

        # Outliers
        st.write("**Outlier Detection**")
        col1, col2 = st.columns(2)
        for col, key in zip([col1, col2], ['outliers_revenue_iqr', 'outliers_profit_iqr']):
            with col:
                r = results[key]
                st.metric(f"{key.split('_')[1].title()} Outliers (IQR)",
                         f"{r['outlier_count']} ({r['outlier_percentage']:.2f}%)")

        # Forecasts
        st.write("**Forecasting Results**")
        col1, col2 = st.columns(2)

        with col1:
            arima = results.get('arima_forecast', {})
            if 'forecast' in arima:
                st.write("**ARIMA Forecast (12 months)**")
                fc_df = pd.DataFrame(list(arima['forecast'].items()), columns=['Month', 'Forecast'])
                show_money_table(fc_df)

        with col2:
            hw = results.get('holt_winters_forecast', {})
            if 'forecast' in hw:
                st.write("**Holt-Winters Forecast (12 months)**")
                fc_df = pd.DataFrame(list(hw['forecast'].items()), columns=['Month', 'Forecast'])
                show_money_table(fc_df)

        # AI Explanation
        if st.button("Explain Statistical Results", key="explain_stats"):
            run_insight('stats', explainer, lambda: explainer.explain_statistical_results(results))
        show_saved_insight('stats')


def render_ml_tab(loader: DataLoader, explainer: AIExplainer):
    """Render ML model tab."""
    st.subheader("🤖 Machine Learning Model")

    col1, col2 = st.columns([1, 2])

    with col1:
        st.write("**Model Configuration**")
        target = st.selectbox("Target Variable", ['Revenue', 'Profit'], index=0)
        model_type = st.selectbox("Model Type", ['rf', 'gb', 'ridge'],
                                 format_func=lambda x: {'rf': 'Random Forest', 'gb': 'Gradient Boosting', 'ridge': 'Ridge Regression'}[x])
        n_trials = st.slider("Optuna Trials", 10, 100, 30)

        if st.button("Train Model", type="primary"):
            with st.spinner(f"Training {model_type.upper()} with Optuna ({n_trials} trials)..."):
                ml_model = train_sales_model(loader.df, target=target, model_type=model_type, n_trials=n_trials)
                eval_results = ml_model.evaluate()
                stability = ml_model.stability_check()
                feature_imp = ml_model.get_feature_importance()

                st.session_state['ml_model'] = ml_model
                st.session_state['ml_results'] = {
                    **eval_results,
                    'model_type': model_type,
                    'target': target,
                    **stability
                }
                st.session_state['feature_importance'] = feature_imp
                forget_insight('ml')
                st.success("Model trained successfully!")

    with col2:
        if 'ml_results' in st.session_state:
            results = st.session_state['ml_results']
            feat_imp = st.session_state.get('feature_importance', {})

            names = {'rf': 'Random Forest', 'gb': 'Gradient Boosting', 'ridge': 'Ridge Regression'}
            st.caption(f"Results for {names[results['model_type']]} predicting {results['target']}")

            # Metrics
            mcol1, mcol2, mcol3, mcol4 = st.columns(4)
            mcol1.metric("R² Score", f"{results['r2']:.3f}")
            mcol2.metric("RMSE", f"${results['rmse']:,.0f}")
            mcol3.metric("MAE", f"${results['mae']:,.0f}")
            mcol4.metric("Stability", results.get('stability', 'N/A'))

            # Feature importance
            if feat_imp:
                st.write("**Top Feature Importance**")
                fi_df = pd.DataFrame(list(feat_imp.items())[:15], columns=['Feature', 'Importance'])
                fig = px.bar(fi_df, x='Importance', y='Feature', orientation='h',
                            title='Feature Importance', template='plotly_white')
                fig.update_layout(yaxis={'categoryorder': 'total ascending'}, height=500)
                show_chart(fig)

            # Stability
            if 'r2_scores' in results:
                st.write("**Stability Check (5 runs)**")
                stability_df = pd.DataFrame({'Run': range(1, 6), 'R²': results['r2_scores']})
                fig = px.line(stability_df, x='Run', y='R²', markers=True,
                             title='Model Stability Across Runs', template='plotly_white')
                fig.add_hline(y=results['mean_r2'], line_dash="dash", line_color="red",
                             annotation_text=f"Mean: {results['mean_r2']:.3f}")
                show_chart(fig)

    # AI Explanation
    if 'ml_results' in st.session_state:
        if st.button("Explain ML Results", key="explain_ml"):
            run_insight('ml', explainer, lambda: explainer.explain_ml_results(
                st.session_state['ml_results'], st.session_state.get('feature_importance', {})))
        show_saved_insight('ml')


def render_forecast_tab(analyzer: StatisticalAnalyzer, explainer: AIExplainer):
    """Render forecasting tab."""
    st.subheader("🔮 Sales Forecasting")

    col1, col2 = st.columns([1, 2])

    with col1:
        st.write("**Forecast Configuration**")
        model_choice = st.selectbox("Forecasting Model", ['ARIMA', 'Holt-Winters', 'Both'])
        forecast_months = st.slider("Forecast Horizon (months)", 3, 24, 12)

        if st.button("Generate Forecast", type="primary"):
            with st.spinner("Generating forecasts..."):
                forecasts = {}

                if model_choice in ['ARIMA', 'Both']:
                    forecasts['arima'] = analyzer.arima_forecast(steps=forecast_months)

                if model_choice in ['Holt-Winters', 'Both']:
                    forecasts['holt_winters'] = analyzer.holt_winters_forecast(steps=forecast_months)

                st.session_state['forecasts'] = forecasts
                st.session_state['forecast_months'] = forecast_months
                forget_insight('forecast')
                for name, result in forecasts.items():
                    if 'error' in result:
                        st.error(f"{name.replace('_', ' ').title()} failed: {result['error']}")
                if all('forecast' in f for f in forecasts.values()):
                    st.success("Forecasts generated!")

    with col2:
        if 'forecasts' in st.session_state:
            forecasts = st.session_state['forecasts']

            # Plot forecasts
            fig = go.Figure()

            # Historical data
            monthly = analyzer.monthly_revenue.reset_index()
            monthly.columns = ['Date', 'Revenue']
            fig.add_trace(go.Scatter(x=monthly['Date'], y=monthly['Revenue'],
                                    name='Historical', line=dict(color='#0ea5e9', width=2)))

            colors = {'arima': '#8b5cf6', 'holt_winters': '#16a34a'}

            for model_name, forecast in forecasts.items():
                if 'forecast' in forecast and forecast['forecast']:
                    fc_dates = pd.to_datetime(list(forecast['forecast'].keys()))
                    fc_values = list(forecast['forecast'].values())
                    fig.add_trace(go.Scatter(x=fc_dates, y=fc_values,
                                            name=model_name.replace('_', ' ').title(),
                                            line=dict(color=colors.get(model_name, '#888'), width=2, dash='dash')))

                    # Confidence intervals if available
                    if 'confidence_intervals' in forecast:
                        lower_dates = pd.to_datetime(list(forecast['confidence_intervals']['lower'].keys()))
                        lower_vals = list(forecast['confidence_intervals']['lower'].values())
                        upper_dates = pd.to_datetime(list(forecast['confidence_intervals']['upper'].keys()))
                        upper_vals = list(forecast['confidence_intervals']['upper'].values())

                        fig.add_trace(go.Scatter(x=lower_dates, y=lower_vals,
                                                name=f'{model_name} Lower CI',
                                                mode='lines', line=dict(width=0), showlegend=False))
                        fig.add_trace(go.Scatter(x=upper_dates, y=upper_vals,
                                                name=f'{model_name} Upper CI',
                                                fill='tonexty', fillcolor='rgba(99, 102, 241, 0.15)',
                                                mode='lines', line=dict(width=0), showlegend=False))

            fig.update_layout(title=f"Sales Forecast - Next {st.session_state['forecast_months']} Months",
                             template='plotly_white', height=500, hovermode='x unified')
            show_chart(fig)

            # Forecast tables
            for model_name, forecast in forecasts.items():
                if 'forecast' in forecast and forecast['forecast']:
                    with st.expander(f"{model_name.replace('_', ' ').title()} Details"):
                        fc_df = pd.DataFrame(list(forecast['forecast'].items()), columns=['Month', 'Forecast'])
                        show_money_table(fc_df)

                        if 'confidence_intervals' in forecast:
                            ci_df = pd.DataFrame({
                                'Month': list(forecast['confidence_intervals']['lower'].keys()),
                                'Lower': list(forecast['confidence_intervals']['lower'].values()),
                                'Upper': list(forecast['confidence_intervals']['upper'].values())
                            })
                            show_money_table(ci_df)

    # AI Explanation
    if 'forecasts' in st.session_state:
        if st.button("Explain Forecast", key="explain_fc"):
            run_insight('forecast', explainer,
                        lambda: explainer.explain_forecast(st.session_state['forecasts']))
        show_saved_insight('forecast')


SAMPLE_QUERIES = {
    "Revenue by Category & Month": """
SELECT
    Product_Category,
    strftime(Date, '%Y-%m') AS Sales_Month,
    ROUND(SUM(Revenue), 2) AS Total_Revenue,
    COUNT(*) AS Transactions
FROM sales_data
GROUP BY Product_Category, Sales_Month
ORDER BY Sales_Month, Total_Revenue DESC
""".strip(),
    "Top 10 Customers by Revenue": """
SELECT
    Customer_ID,
    Customer_Name,
    Customer_Segment,
    Country,
    SUM(Revenue) as Total_Revenue,
    COUNT(DISTINCT Order_ID) as Orders
FROM sales_data
GROUP BY Customer_ID, Customer_Name, Customer_Segment, Country
ORDER BY Total_Revenue DESC
LIMIT 10
""".strip(),
    "Discount Impact Analysis": """
SELECT
    CASE
        WHEN Discount = 0 THEN 'No Discount'
        WHEN Discount <= 0.1 THEN 'Low (0-10%)'
        WHEN Discount <= 0.2 THEN 'Medium (10-20%)'
        WHEN Discount <= 0.3 THEN 'High (20-30%)'
        ELSE 'Very High (>30%)'
    END as Discount_Tier,
    COUNT(*) as Transactions,
    AVG(Revenue) as Avg_Revenue,
    AVG(Profit_Margin) as Avg_Margin
FROM sales_data
GROUP BY Discount_Tier
ORDER BY MIN(Discount)
""".strip(),
    "Seasonal Trends by Quarter": """
SELECT
    Year,
    Quarter,
    SUM(Revenue) as Quarterly_Revenue,
    AVG(Revenue) as Avg_Transaction,
    COUNT(*) as Transactions
FROM sales_data
GROUP BY Year, Quarter
ORDER BY Year, Quarter
""".strip(),
}

CUSTOM_QUERY = "Custom Query"
DEFAULT_CUSTOM_SQL = "SELECT *\nFROM sales_data\nLIMIT 10"

SAMPLE_QUESTIONS = [
    "Which product category generates the most profit?",
    "What is the revenue trend by quarter?",
    "Which customer segment has the highest average order value?",
    "How does discount affect profit margins?",
    "What are the top 5 countries by revenue?",
    "Is there a seasonal pattern in sales?",
    "Which shipping mode is most profitable?",
    "What's the correlation between quantity and revenue?"
]
CUSTOM_QUESTION = "Custom Question"


def switch_sample(select_key: str, text_key: str, custom: str, samples: dict):
    """Fill the text box for the chosen sample, keeping the user's own draft."""
    choice = st.session_state[select_key]
    if st.session_state.get(f'{text_key}_previous', custom) == custom:
        st.session_state[f'{text_key}_draft'] = st.session_state[text_key]
    if choice == custom:
        st.session_state[text_key] = st.session_state.get(f'{text_key}_draft', '')
    else:
        st.session_state[text_key] = samples[choice]
    st.session_state[f'{text_key}_previous'] = choice
    st.session_state.pop(f'{text_key}_result', None)
    if text_key == 'qa_text':
        forget_insight('qa')


def render_sql_tab(loader: DataLoader):
    """Render SQL query interface."""
    st.subheader("🗄️ SQL Query Interface (Read-Only)")

    st.info("Query the `sales_data` table using DuckDB SQL. Only SELECT statements are allowed. "
            "Put text values in single quotes, for example `Country = 'Japan'`.")

    with st.expander("Available columns"):
        columns = pd.DataFrame({'Column': loader.df.columns,
                                'Type': [str(t) for t in loader.df.dtypes]})
        st.dataframe(columns, width="stretch", hide_index=True)

    st.session_state.setdefault('sql_text', DEFAULT_CUSTOM_SQL)
    st.selectbox("Sample Queries", [CUSTOM_QUERY] + list(SAMPLE_QUERIES), key='sql_sample',
                 on_change=switch_sample,
                 args=('sql_sample', 'sql_text', CUSTOM_QUERY, SAMPLE_QUERIES))
    query = st.text_area("SQL Query", key='sql_text', height=230)

    if st.button("Execute Query", type="primary"):
        st.session_state.pop('sql_text_result', None)
        if not query.strip():
            st.warning("Type a query first, for example: SELECT * FROM sales_data LIMIT 10")
        else:
            try:
                with st.spinner("Executing query..."):
                    st.session_state['sql_text_result'] = (query, loader.run_query(query))
            except Exception as e:
                st.error(f"Query error: {e}")
                if '"' in query:
                    st.info("Double quotes mean a column name. Use single quotes for text values.")

    if 'sql_text_result' in st.session_state:
        ran, result = st.session_state['sql_text_result']
        if ran != query:
            st.caption("The query has changed. Click Execute Query to refresh the results.")
        if len(result) == 0:
            st.info("Query returned no results")
        else:
            st.success(f"Query returned {len(result):,} rows")
            st.dataframe(result, width="stretch", hide_index=True)
            st.download_button("Download CSV", result.to_csv(index=False), "query_result.csv",
                               "text/csv", on_click="ignore")


def render_qa_tab(loader: DataLoader, analyzer: StatisticalAnalyzer, explainer: AIExplainer):
    """Render Q&A tab."""
    st.subheader("❓ Ask Questions About Your Data")

    samples = {q: q for q in SAMPLE_QUESTIONS}
    st.session_state.setdefault('qa_text', '')
    st.selectbox("Sample Questions", [CUSTOM_QUESTION] + SAMPLE_QUESTIONS, key='qa_sample',
                 on_change=switch_sample,
                 args=('qa_sample', 'qa_text', CUSTOM_QUESTION, samples))
    question = st.text_area("Your Question", key='qa_text', height=100,
                            placeholder="Ask anything about the sales data...")

    if st.button("Get Answer", type="primary"):
        forget_insight('qa')
        if not question.strip():
            st.warning("Type a question or pick a sample one first.")
        else:
            context = get_business_context(loader, analyzer, data_key(loader))
            run_insight('qa', explainer, lambda: explainer.answer_question(question, context))
            st.session_state['qa_text_result'] = question

    if 'saved_qa' in st.session_state:
        st.caption(f"Question: {st.session_state.get('qa_text_result', '')}")
        show_saved_insight('qa')


def main():
    """Main Streamlit application."""
    render_header()

    # Load data
    with st.spinner("Loading sales data..."):
        loader = load_data()

    # Initialize analyzers
    analyzer = get_analyzer(loader)
    explainer = get_explainer()

    # Render KPI cards
    render_kpi_cards(loader)

    st.divider()

    # Main tabs
    tabs = st.tabs([
        "📈 Overview",
        "🔍 Data Profile",
        "📐 Statistics",
        "🤖 ML Model",
        "🔮 Forecasting",
        "🗄️ SQL Query",
        "❓ Q&A"
    ])

    with tabs[0]:
        render_overview_tab(loader, analyzer, explainer)

    with tabs[1]:
        render_data_profile_tab(loader, explainer)

    with tabs[2]:
        render_statistics_tab(analyzer, explainer)

    with tabs[3]:
        render_ml_tab(loader, explainer)

    with tabs[4]:
        render_forecast_tab(analyzer, explainer)

    with tabs[5]:
        render_sql_tab(loader)

    with tabs[6]:
        render_qa_tab(loader, analyzer, explainer)

    # Settings footer (replaces sidebar)
    with st.expander("⚙️ Settings & Info", expanded=False):
        col1, col2, col3 = st.columns(3)

        with col1:
            st.subheader("🔑 API Configuration")
            st.text_input("Gemini API Key", type="password",
                                   help="Enter your Google Gemini API key for AI explanations",
                                   key="api_key_input")
            if st.session_state.get('api_key_input'):
                st.success("API key set for this session.")

        with col2:
            st.subheader("📊 Dataset Info")
            st.write(f"**Rows:** {len(loader.df):,}")
            st.write(f"**Columns:** {len(loader.df.columns)}")
            st.write(f"**Date Range:** {loader.df['Date'].min().strftime('%Y-%m-%d')} to {loader.df['Date'].max().strftime('%Y-%m-%d')}")

        with col3:
            st.subheader("🛠️ Tech Stack")
            st.markdown("""
            - **Streamlit** - Web App Framework
            - **DuckDB** - In-memory SQL Analytics
            - **Pandas/NumPy** - Data Processing
            - **SciPy/Statsmodels** - Statistical Analysis
            - **Scikit-learn** - Machine Learning
            - **Optuna** - Hyperparameter Tuning
            - **Gemini API** - AI Explanations
            - **Plotly** - Interactive Visualizations
            """)

        st.divider()
        if st.button("Clear Cache & Reload", type="secondary"):
            st.cache_resource.clear()
            st.cache_data.clear()
            st.rerun()


if __name__ == "__main__":
    main()