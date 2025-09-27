import streamlit as st
import pandas as pd
import plotly.express as px
import numpy as np

# --- Streamlit Setup ---
st.set_page_config(
    page_title="E-commerce Sales & Orders Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Title and Description
st.title("💰 E-commerce Sales & Orders Dashboard")
st.markdown("A combined analysis of customer demographics and product sales.")
st.markdown("---")

# --- Function Definitions ---

def derive_gender(sal):
    """Derives gender from salutation."""
    if pd.isna(sal):
        return "Other/Unknown"
    sal = str(sal).strip()
    if sal in ["Mr.", "Dr.", "Prof."]:
        return "Male"
    elif sal in ["Ms.", "Miss", "Mrs."]:
        return "Female"
    else:
        return "Other/Unknown"

def extract_city(address):
    """Extracts a simplified city name from the full address string."""
    if pd.isna(address):
        return "Unknown"
    
    address = str(address)
    parts = [p.strip() for p in address.split(",")]
    
    if len(parts) >= 2:
        city = parts[-2].strip()
    else:
        city = parts[-1].strip()

    # Standardization
    city = city.replace("New Delhi", "Delhi").replace("Mumbai", "Maharashtra").replace("Kolkata", "West Bengal")
    city = city.replace("Bangalore", "Karnataka").replace("Ranga reddy Telangana", "Hyderabad").replace("Andhra", "Visakhapatnam")
    
    city_parts = city.split()
    return city_parts[0] if city_parts else "Unknown"

def safe_file_load(filename, required_cols=None):
    """Safely load CSV file with error handling."""
    try:
        df = pd.read_csv(filename)
        st.success(f"✅ Successfully loaded {filename} with {len(df)} rows")
        
        # Display column info
        st.info(f"Columns in {filename}: {', '.join(df.columns.tolist())}")
        
        if required_cols:
            missing_cols = [col for col in required_cols if col not in df.columns]
            if missing_cols:
                st.warning(f"Missing expected columns in {filename}: {missing_cols}")
        
        return df
    except FileNotFoundError:
        st.error(f"❌ File '{filename}' not found. Please upload this file.")
        return None
    except Exception as e:
        st.error(f"❌ Error loading {filename}: {str(e)}")
        return None

def standardize_columns(df, filename):
    """Standardize column names."""
    original_cols = df.columns.tolist()
    df.columns = df.columns.str.lower().str.replace(' ', '_').str.replace('-', '_')
    
    new_cols = df.columns.tolist()
    if original_cols != new_cols:
        st.info(f"Standardized column names in {filename}")
    
    return df

def find_order_id_column(df, filename):
    """Find the order ID column in the dataframe."""
    possible_order_cols = ['order_id', 'orderid', 'order_number', 'id']
    
    for col in possible_order_cols:
        if col in df.columns:
            if col != 'order_id':
                df = df.rename(columns={col: 'order_id'})
                st.info(f"Using '{col}' as order_id in {filename}")
            return df, True
    
    st.error(f"❌ Could not find order ID column in {filename}. Available columns: {df.columns.tolist()}")
    return df, False

# ----------------------------------------------------------------------
# --- Data Loading, Fixing, and Merging ---
# ----------------------------------------------------------------------

st.info("🔄 Loading and processing data...")

# 1. Load Customer/Order Data
df_customers = safe_file_load('customers.csv')
if df_customers is None:
    st.stop()

# 2. Load Product/Order Item Data  
df_products = safe_file_load('products.csv')
if df_products is None:
    st.stop()

try:
    # Standardize column names
    df_customers = standardize_columns(df_customers, 'customers.csv')
    df_products = standardize_columns(df_products, 'products.csv')
    
    # Find and standardize order ID columns
    df_customers, customers_has_order_id = find_order_id_column(df_customers, 'customers.csv')
    df_products, products_has_order_id = find_order_id_column(df_products, 'products.csv')
    
    if not (customers_has_order_id and products_has_order_id):
        st.error("❌ Cannot proceed without order_id columns in both files.")
        st.stop()

    # Convert order_id to numeric and handle errors
    df_customers['order_id'] = pd.to_numeric(df_customers['order_id'], errors='coerce')
    df_products['order_id'] = pd.to_numeric(df_products['order_id'], errors='coerce')
    
    # Remove rows with invalid order_ids
    customers_before = len(df_customers)
    products_before = len(df_products)
    
    df_customers = df_customers.dropna(subset=['order_id'])
    df_products = df_products.dropna(subset=['order_id'])
    
    df_customers['order_id'] = df_customers['order_id'].astype(int)
    df_products['order_id'] = df_products['order_id'].astype(int)
    
    if len(df_customers) < customers_before:
        st.warning(f"Removed {customers_before - len(df_customers)} customer rows with invalid order_ids")
    if len(df_products) < products_before:
        st.warning(f"Removed {products_before - len(df_products)} product rows with invalid order_ids")

    # --- Product Data Processing ---
    # Check for required columns in products data
    required_product_cols = ['product_qty', 'product_price']
    missing_product_cols = [col for col in required_product_cols if col not in df_products.columns]
    
    if missing_product_cols:
        st.error(f"❌ Missing required columns in products.csv: {missing_product_cols}")
        st.info("Available columns: " + ", ".join(df_products.columns.tolist()))
        st.stop()
    
    # Convert numeric columns
    df_products['product_qty'] = pd.to_numeric(df_products['product_qty'], errors='coerce').fillna(0)
    df_products['product_price'] = pd.to_numeric(df_products['product_price'], errors='coerce').fillna(0)
    
    df_products['Total Item Price'] = df_products['product_qty'] * df_products['product_price']

    # --- Order Summary & Aggregation ---
    df_order_summary = df_products.groupby('order_id').agg(
        Total_Order_Value=('Total Item Price', 'sum'),
        Total_Items=('product_qty', 'sum'),
        Unique_Products=('product_id', 'nunique') if 'product_id' in df_products.columns else ('product_name', 'nunique')
    ).reset_index()

    # --- Merge DataFrames ---
    df = pd.merge(df_customers, df_order_summary, on='order_id', how='left')
    
    # Fill NaN values for orders with no product data
    df['Total_Order_Value'] = df['Total_Order_Value'].fillna(0)
    df['Total_Items'] = df['Total_Items'].fillna(0)
    df['Unique_Products'] = df['Unique_Products'].fillna(0)
    
    st.success(f"✅ Successfully merged data: {len(df)} total records")

    # --- Feature Engineering ---
    # Handle column renaming safely
    rename_dict = {}
    if 'sal' in df.columns:
        rename_dict['sal'] = 'Salutation'
    if 'pin_code' in df.columns:
        rename_dict['pin_code'] = 'Pin Code'
    if 'created_at' in df.columns:
        rename_dict['created_at'] = 'Order Date'
    
    df = df.rename(columns=rename_dict)

    # Apply feature engineering
    if 'Salutation' in df.columns:
        df["Gender"] = df["Salutation"].apply(derive_gender)
    else:
        df["Gender"] = "Unknown"
        st.warning("No salutation column found, setting all genders to 'Unknown'")

    if 'address' in df.columns:
        df["City"] = df["address"].apply(extract_city)
    else:
        df["City"] = "Unknown"
        st.warning("No address column found, setting all cities to 'Unknown'")

    # Handle Date Processing
    date_col = 'Order Date' if 'Order Date' in df.columns else 'created_at'
    if date_col in df.columns:
        df["Order Date"] = pd.to_datetime(df[date_col], errors='coerce')
        df["Date"] = df["Order Date"].dt.date
        df["Order Hour"] = df["Order Date"].dt.hour
        df["Order Day"] = df["Order Date"].dt.day_name()
        
        # Remove rows where Order Date could not be parsed
        date_nulls = df["Order Date"].isna().sum()
        if date_nulls > 0:
            st.warning(f"Removed {date_nulls} rows with invalid dates")
            df = df.dropna(subset=['Order Date'])
    else:
        st.warning("No date column found, creating dummy dates")
        df["Order Date"] = pd.Timestamp.now()
        df["Date"] = pd.Timestamp.now().date()
        df["Order Hour"] = 12
        df["Order Day"] = "Monday"

    # ----------------------------------------------------------------------
    # --- Dashboard Layout and Metrics ---
    # ----------------------------------------------------------------------

    # --- Sidebar Filters ---
    st.sidebar.header("Dashboard Filters")
    
    if 'state' in df.columns:
        valid_states = df["state"].dropna().unique()
        if len(valid_states) > 0:
            selected_state = st.sidebar.multiselect(
                "Filter by State", options=valid_states, default=valid_states
            )
            df_filtered = df[df["state"].isin(selected_state)]
        else:
            df_filtered = df
            st.sidebar.info("No state data available")
    else:
        df_filtered = df
        st.sidebar.info("No state column found")

    # --- KPI Calculation ---
    total_orders = df_filtered['order_id'].nunique()
    total_revenue = df_filtered["Total_Order_Value"].sum()
    average_order_value = total_revenue / total_orders if total_orders > 0 else 0
    
    if 'state' in df_filtered.columns:
        unique_states = df_filtered["state"].nunique()
    else:
        unique_states = 0
        
    latest_order_date = (
        df_filtered["Order Date"].max().strftime("%Y-%m-%d")
        if not df_filtered["Order Date"].isna().all()
        else "N/A"
    )

    # --- Key Metrics ---
    st.header("📊 Key Performance Indicators")
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(label="Total Orders Placed", value=f"{total_orders:,}")
    with col2:
        st.metric(label="Total Revenue", value=f"₹ {total_revenue:,.2f}")
    with col3:
        st.metric(label="Avg. Order Value (AOV)", value=f"₹ {average_order_value:,.2f}")
    with col4:
        st.metric(label="Latest Order Date", value=latest_order_date)

    # =========================================================================
    # --- Customer Segmentation & Business Intelligence ---
    # =========================================================================
    st.header("🎯 Customer Segmentation & Business Intelligence")
    
    # Customer Value Segmentation
    col_seg1, col_seg2 = st.columns(2)
    
    with col_seg1:
        # Customer segments by order value
        def categorize_customers(order_value):
            if order_value >= 10000:
                return "Premium (₹10k+)"
            elif order_value >= 5000:
                return "High Value (₹5k-10k)"
            elif order_value >= 2000:
                return "Medium Value (₹2k-5k)"
            elif order_value >= 500:
                return "Low Value (₹500-2k)"
            else:
                return "Budget (<₹500)"
        
        df_filtered['Customer_Segment'] = df_filtered['Total_Order_Value'].apply(categorize_customers)
        segment_analysis = df_filtered.groupby('Customer_Segment').agg(
            Customer_Count=('order_id', 'count'),
            Total_Revenue=('Total_Order_Value', 'sum'),
            Avg_Order_Value=('Total_Order_Value', 'mean')
        ).reset_index()
        
        fig_segments = px.treemap(
            segment_analysis,
            path=['Customer_Segment'],
            values='Total_Revenue',
            color='Customer_Count',
            title="Customer Segments by Revenue & Count",
            color_continuous_scale='RdYlBu',
            template="plotly_white"
        )
        st.plotly_chart(fig_segments, use_container_width=True)
    
    with col_seg2:
        # Average order value by segment
        fig_aov_segment = px.bar(
            segment_analysis,
            x='Customer_Segment',
            y='Avg_Order_Value',
            title='Average Order Value by Segment',
            color='Avg_Order_Value',
            color_continuous_scale=px.colors.sequential.Plasma,
            text=segment_analysis['Avg_Order_Value'].apply(lambda x: f'₹{x:,.0f}'),
            template="plotly_white"
        )
        fig_aov_segment.update_layout(xaxis_tickangle=-45, showlegend=False)
        st.plotly_chart(fig_aov_segment, use_container_width=True)

    # Business Performance Metrics
    col_perf1, col_perf2, col_perf3 = st.columns(3)
    
    with col_perf1:
        # Orders by day of week
        if 'Order Day' in df_filtered.columns:
            day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
            day_performance = df_filtered['Order Day'].value_counts().reindex(day_order, fill_value=0).reset_index()
            day_performance.columns = ['Day', 'Order Count']
            
            fig_day_performance = px.bar(
                day_performance,
                x='Day',
                y='Order Count',
                title='Orders by Day of Week',
                color='Order Count',
                color_continuous_scale=px.colors.sequential.Blues,
                text='Order Count',
                template="plotly_white"
            )
            fig_day_performance.update_layout(xaxis_tickangle=-45, showlegend=False)
            st.plotly_chart(fig_day_performance, use_container_width=True)
    
    with col_perf2:
        # Revenue by day of week
        if 'Order Day' in df_filtered.columns:
            day_revenue = df_filtered.groupby('Order Day')['Total_Order_Value'].sum().reindex(day_order, fill_value=0).reset_index()
            day_revenue.columns = ['Day', 'Revenue']
            
            fig_day_revenue = px.line(
                day_revenue,
                x='Day',
                y='Revenue',
                title='Revenue by Day of Week',
                markers=True,
                template="plotly_white"
            )
            fig_day_revenue.update_layout(xaxis_tickangle=-45)
            st.plotly_chart(fig_day_revenue, use_container_width=True)
    
    with col_perf3:
        # Peak hours heatmap
        if 'Order Hour' in df_filtered.columns and 'Order Day' in df_filtered.columns:
            heatmap_data = df_filtered.pivot_table(
                values='order_id', 
                index='Order Day', 
                columns='Order Hour', 
                aggfunc='count', 
                fill_value=0
            )
            
            fig_heatmap = px.imshow(
                heatmap_data,
                title="Order Heatmap: Hour vs Day",
                labels={'x': 'Hour of Day', 'y': 'Day of Week', 'color': 'Orders'},
                aspect='auto',
                template="plotly_white"
            )
            st.plotly_chart(fig_heatmap, use_container_width=True)

    # =========================================================================
    # --- Product Performance & Inventory Insights ---
    # =========================================================================
    if len(df_products) > 0:
        st.header("📦 Product Performance & Inventory Insights")
        col_prod1, col_prod2, col_prod3 = st.columns(3)
        
        # Filter products based on filtered orders
        filtered_product_df = df_products.loc[df_products['order_id'].isin(df_filtered['order_id'].unique())]
        
        with col_prod1:
            if 'product_name' in filtered_product_df.columns and len(filtered_product_df) > 0:
                # Product quantity sold
                product_qty = filtered_product_df.groupby('product_name')['product_qty'].sum().nlargest(10).reset_index()
                product_qty.columns = ['Product', 'Quantity Sold']
                
                fig_qty = px.bar(
                    product_qty,
                    x='Quantity Sold',
                    y='Product',
                    orientation='h',
                    title='Top 10 Products by Quantity Sold',
                    color='Quantity Sold',
                    color_continuous_scale=px.colors.sequential.Oranges,
                    text='Quantity Sold',
                    template="plotly_white"
                )
                fig_qty.update_layout(showlegend=False, yaxis={'categoryorder': 'total ascending'})
                st.plotly_chart(fig_qty, use_container_width=True)
        
        with col_prod2:
            if 'product_name' in filtered_product_df.columns and len(filtered_product_df) > 0:
                # Product order frequency
                product_orders = filtered_product_df.groupby('product_name')['order_id'].nunique().nlargest(10).reset_index()
                product_orders.columns = ['Product', 'Orders']
                
                fig_freq = px.bar(
                    product_orders,
                    x='Orders',
                    y='Product',
                    orientation='h',
                    title='Top 10 Products by Order Frequency',
                    color='Orders',
                    color_continuous_scale=px.colors.sequential.Greens,
                    text='Orders',
                    template="plotly_white"
                )
                fig_freq.update_layout(showlegend=False, yaxis={'categoryorder': 'total ascending'})
                st.plotly_chart(fig_freq, use_container_width=True)
        
        with col_prod3:
            if 'product_name' in filtered_product_df.columns and 'product_price' in filtered_product_df.columns and len(filtered_product_df) > 0:
                # Average product price analysis
                avg_prices = filtered_product_df.groupby('product_name')['product_price'].mean().nlargest(10).reset_index()
                avg_prices.columns = ['Product', 'Avg Price']
                
                fig_price = px.bar(
                    avg_prices,
                    x='Avg Price',
                    y='Product',
                    orientation='h',
                    title='Top 10 Products by Average Price',
                    color='Avg Price',
                    color_continuous_scale=px.colors.sequential.Purples,
                    text=avg_prices['Avg Price'].apply(lambda x: f'₹{x:,.0f}'),
                    template="plotly_white"
                )
                fig_price.update_layout(showlegend=False, yaxis={'categoryorder': 'total ascending'})
                st.plotly_chart(fig_price, use_container_width=True)
        
        # Advanced Product Analysis
        col_adv1, col_adv2 = st.columns(2)
        
        with col_adv1:
            if len(filtered_product_df) > 0:
                # Price vs Quantity correlation
                if 'product_price' in filtered_product_df.columns and 'product_qty' in filtered_product_df.columns:
                    price_qty_data = filtered_product_df.groupby('product_name').agg({
                        'product_price': 'mean',
                        'product_qty': 'sum',
                        'Total Item Price': 'sum'
                    }).reset_index()
                    
                    fig_scatter = px.scatter(
                        price_qty_data,
                        x='product_price',
                        y='product_qty',
                        size='Total Item Price',
                        hover_name='product_name',
                        title='Price vs Quantity Analysis',
                        labels={'product_price': 'Average Price (₹)', 'product_qty': 'Total Quantity Sold'},
                        template="plotly_white"
                    )
                    st.plotly_chart(fig_scatter, use_container_width=True)
        
        with col_adv2:
            if len(filtered_product_df) > 0:
                # Revenue distribution by product category (if available)
                product_performance = filtered_product_df.groupby('product_name')['Total Item Price'].sum().reset_index()
                product_performance.columns = ['Product', 'Revenue']
                product_performance = product_performance.nlargest(15, 'Revenue')
                
                fig_waterfall = px.bar(
                    product_performance,
                    x='Product',
                    y='Revenue',
                    title='Product Revenue Distribution (Top 15)',
                    color='Revenue',
                    color_continuous_scale=px.colors.sequential.Viridis,
                    template="plotly_white"
                )
                fig_waterfall.update_layout(xaxis_tickangle=-45, showlegend=False)
                st.plotly_chart(fig_waterfall, use_container_width=True)

        # =========================================================================
    # --- Advanced Business Analytics ---
    # =========================================================================
    st.header("📊 Advanced Business Analytics")
    
    # Key Business Metrics Cards
    col_metrics1, col_metrics2, col_metrics3, col_metrics4, col_metrics5 = st.columns(5)
    
    with col_metrics1:
        # Customer acquisition by state diversity
        customer_diversity = df_filtered['state'].nunique() if 'state' in df_filtered.columns else 0
        st.metric("Market Reach", f"{customer_diversity} States", delta="Geographic Diversity")
    
    with col_metrics2:
        # Average items per order
        avg_items = df_filtered['Total_Items'].mean() if df_filtered['Total_Items'].sum() > 0 else 0
        st.metric("Avg Items/Order", f"{avg_items:.1f}", delta="Basket Size")
    
    with col_metrics3:
        # Gender distribution dominance
        if 'Gender' in df_filtered.columns:
            gender_dist = df_filtered['Gender'].value_counts()
            dominant_gender = gender_dist.index[0] if len(gender_dist) > 0 else "Unknown"
            gender_pct = (gender_dist.iloc[0] / len(df_filtered) * 100) if len(df_filtered) > 0 else 0
            st.metric("Dominant Gender", dominant_gender, f"{gender_pct:.1f}%")
        else:
            st.metric("Gender Analysis", "N/A", "No data")
    
    with col_metrics4:
        # Peak shopping hour
        if 'Order Hour' in df_filtered.columns and len(df_filtered) > 0:
            peak_hour = df_filtered['Order Hour'].mode().iloc[0] if len(df_filtered['Order Hour'].mode()) > 0 else "N/A"
            peak_orders = df_filtered['Order Hour'].value_counts().iloc[0] if len(df_filtered) > 0 else 0
            st.metric("Peak Hour", f"{peak_hour}:00", f"{peak_orders} orders")
        else:
            st.metric("Peak Hour", "N/A", "No data")
    
    with col_metrics5:
        # Revenue concentration
        if len(df_filtered) > 0:
            top_state_revenue = df_filtered.groupby('state')['Total_Order_Value'].sum().max() if 'state' in df_filtered.columns else 0
            total_revenue_check = df_filtered['Total_Order_Value'].sum()
            concentration = (top_state_revenue / total_revenue_check * 100) if total_revenue_check > 0 else 0
            st.metric("Revenue Concentration", f"{concentration:.1f}%", "Top State Share")
        else:
            st.metric("Revenue Concentration", "0%", "No data")

    # Advanced Analytics Charts
    col_analytics1, col_analytics2 = st.columns(2)
    
    with col_analytics1:
        # Order value distribution
        if len(df_filtered) > 0 and df_filtered['Total_Order_Value'].sum() > 0:
            fig_dist = px.histogram(
                df_filtered[df_filtered['Total_Order_Value'] > 0],
                x='Total_Order_Value',
                nbins=30,
                title='Order Value Distribution',
                labels={'Total_Order_Value': 'Order Value (₹)', 'count': 'Number of Orders'},
                template="plotly_white"
            )
            fig_dist.update_layout(showlegend=False)
            st.plotly_chart(fig_dist, use_container_width=True)
        else:
            st.info("No order value data available for distribution analysis")
    
    with col_analytics2:
        # Cumulative revenue trend
        if len(df_filtered) > 0 and 'Date' in df_filtered.columns:
            daily_revenue = df_filtered.groupby('Date')['Total_Order_Value'].sum().cumsum().reset_index()
            daily_revenue.columns = ['Date', 'Cumulative Revenue']
            
            fig_cumulative = px.area(
                daily_revenue,
                x='Date',
                y='Cumulative Revenue',
                title='Cumulative Revenue Growth',
                template="plotly_white"
            )
            fig_cumulative.update_layout(yaxis_title="Cumulative Revenue (₹)")
            st.plotly_chart(fig_cumulative, use_container_width=True)
        else:
            st.info("No date data available for cumulative analysis")

    # Business Insights Summary
    col_insights1, col_insights2 = st.columns(2)
    
    with col_insights1:
        st.subheader("🎯 Key Business Insights")
        insights = []
        
        if len(df_filtered) > 0:
            # Revenue insights
            if df_filtered['Total_Order_Value'].sum() > 0:
                avg_order = df_filtered['Total_Order_Value'].mean()
                insights.append(f"• Average order value: ₹{avg_order:,.2f}")
                
                high_value_orders = len(df_filtered[df_filtered['Total_Order_Value'] >= avg_order * 2])
                insights.append(f"• High-value orders (2x avg): {high_value_orders} ({high_value_orders/len(df_filtered)*100:.1f}%)")
            
            # Geographic insights
            if 'state' in df_filtered.columns:
                top_state = df_filtered.groupby('state')['Total_Order_Value'].sum().idxmax()
                insights.append(f"• Top revenue state: {top_state}")
            
            # Temporal insights
            if 'Order Day' in df_filtered.columns:
                busiest_day = df_filtered['Order Day'].value_counts().idxmax()
                insights.append(f"• Busiest day: {busiest_day}")
        
        for insight in insights:
            st.write(insight)
    
    with col_insights2:
        st.subheader("📈 Growth Opportunities")
        opportunities = []
        
        if len(df_filtered) > 0:
            # Low performing segments
            if 'Customer_Segment' in df_filtered.columns:
                budget_customers = len(df_filtered[df_filtered['Customer_Segment'] == 'Budget (<₹500)'])
                if budget_customers > 0:
                    opportunities.append(f"• {budget_customers} budget customers could be upsold")
            
            # Geographic expansion
            if 'state' in df_filtered.columns:
                low_revenue_states = df_filtered.groupby('state')['Total_Order_Value'].sum().nsmallest(3)
                if len(low_revenue_states) > 0:
                    opportunities.append("• Focus marketing on underperforming states")
            
            # Product opportunities
            if len(df_products) > 0 and 'product_name' in df_products.columns:
                filtered_products = df_products[df_products['order_id'].isin(df_filtered['order_id'])]
                if len(filtered_products) > 0:
                    unique_products = filtered_products['product_name'].nunique()
                    opportunities.append(f"• {unique_products} products in portfolio - analyze cross-selling")
            
            # Temporal opportunities
            if 'Order Hour' in df_filtered.columns:
                off_peak_hours = df_filtered['Order Hour'].value_counts().nsmallest(3)
                if len(off_peak_hours) > 0:
                    opportunities.append("• Target promotions during off-peak hours")
        
        for opportunity in opportunities:
            st.write(opportunity)

    st.markdown("---")

    # =========================================================================
    # --- Revenue and Product Analysis ---
    # =========================================================================
    st.header("📈 Revenue & Product Performance")
    colE, colF = st.columns(2)

    # Revenue trend
    revenue_by_date = df_filtered.groupby('Date')['Total_Order_Value'].sum().reset_index()
    fig_revenue_trend = px.line(
        revenue_by_date,
        x="Date",
        y="Total_Order_Value",
        title="Revenue Trend Over Time",
        markers=True,
        template="plotly_white"
    )
    fig_revenue_trend.update_layout(yaxis_title="Total Revenue (₹)")
    colE.plotly_chart(fig_revenue_trend, use_container_width=True)

    # Top 5 Products by Revenue
    if 'product_name' in df_products.columns:
        filtered_product_df = df_products.loc[df_products['order_id'].isin(df_filtered['order_id'].unique())]
        if len(filtered_product_df) > 0:
            product_revenue = filtered_product_df.groupby('product_name')['Total Item Price'].sum().nlargest(5).reset_index()
            product_revenue.columns = ["Product Name", "Total Revenue"]

            fig_top_products = px.bar(
                product_revenue,
                x="Total Revenue",
                y="Product Name",
                orientation="h",
                title="Top 5 Products by Revenue",
                color="Total Revenue",
                color_continuous_scale=px.colors.sequential.Plotly3,
                text=product_revenue["Total Revenue"].apply(lambda x: f'₹{x:,.0f}'),
                template="plotly_white"
            )
            fig_top_products.update_layout(showlegend=False, yaxis={'categoryorder': 'total ascending'})
            colF.plotly_chart(fig_top_products, use_container_width=True)
        else:
            colF.info("No product data available for selected filters")
    else:
        colF.info("No product_name column found in products data")

    st.markdown("---")

    # =========================================================================
    # --- Geographical Analysis ---
    # =========================================================================
    st.header("📍 Geographical Analysis")
    col_geo1, col_geo2, col_geo3, col_geo4 = st.columns(4)

    # Revenue by State
    if 'state' in df_filtered.columns:
        state_metrics = df_filtered.groupby('state').agg(
            Order_Count=('order_id', 'nunique'),
            Total_Revenue=('Total_Order_Value', 'sum')
        ).reset_index().sort_values(by='Total_Revenue', ascending=False)
        
        if len(state_metrics) > 0:
            fig_state_revenue = px.bar(
                state_metrics,
                x="Total_Revenue",
                y="state",
                orientation="h",
                title="Total Revenue by State",
                color="Total_Revenue",
                color_continuous_scale=px.colors.sequential.Viridis,
                text=state_metrics["Total_Revenue"].apply(lambda x: f'₹{x:,.0f}'),
                template="plotly_white"
            )
            fig_state_revenue.update_layout(showlegend=False, xaxis_title="Total Revenue (₹)", yaxis_title="State")
            col_geo1.plotly_chart(fig_state_revenue, use_container_width=True)
            
            # Order Count by State
            fig_state_orders = px.bar(
                state_metrics.sort_values(by='Order_Count', ascending=False),
                x="Order_Count",
                y="state",
                orientation="h",
                title="Order Count by State",
                color="Order_Count",
                color_continuous_scale=px.colors.sequential.Plotly3,
                text="Order_Count",
                template="plotly_white"
            )
            fig_state_orders.update_layout(showlegend=False, xaxis_title="Order Count", yaxis_title="State")
            col_geo2.plotly_chart(fig_state_orders, use_container_width=True)
        else:
            col_geo1.info("No state data available")
            col_geo2.info("No state data available")
    else:
        col_geo1.info("No state column found")
        col_geo2.info("No state column found")

    # Revenue by City
    if 'City' in df_filtered.columns:
        city_revenue = df_filtered.groupby("City")["Total_Order_Value"].sum().nlargest(10).reset_index()
        if len(city_revenue) > 0:
            city_revenue.columns = ["City", "Total Revenue"]
            fig_city_revenue = px.pie(
                city_revenue,
                names="City",
                values="Total Revenue",
                title="Top 10 Cities by Revenue",
                hole=0.3,
                template="plotly_white"
            )
            col_geo3.plotly_chart(fig_city_revenue, use_container_width=True)
        else:
            col_geo3.info("No city data available")
        
        # Order Count by City
        city_orders = df_filtered["City"].value_counts().nlargest(10).reset_index()
        city_orders.columns = ["City", "Order Count"]
        if len(city_orders) > 0:
            fig_city_orders = px.pie(
                city_orders,
                names="City",
                values="Order Count",
                title="Top 10 Cities by Orders",
                hole=0.3,
                template="plotly_white"
            )
            col_geo4.plotly_chart(fig_city_orders, use_container_width=True)
        else:
            col_geo4.info("No city data available")
    else:
        col_geo3.info("No city data available")
        col_geo4.info("No city data available")

    st.markdown("---")

    # =========================================================================
    # --- Demographics & Temporal Trends ---
    # =========================================================================
    st.header("🧑‍🤝‍👩 Demographics & Temporal Trends")
    colC, colD = st.columns(2)

    # Revenue by Gender
    gender_revenue = df_filtered.groupby("Gender")["Total_Order_Value"].sum().reset_index()
    gender_revenue.columns = ["Gender", "Total Revenue"]
    fig_gender = px.bar(
        gender_revenue,
        x="Gender",
        y="Total Revenue",
        title="Revenue by Gender (Salutation)",
        color="Gender",
        color_discrete_map={
            "Male": "#4C78A8",
            "Female": "#E45756",
            "Other/Unknown": "#72B7B2",
            "Unknown": "#CCCCCC"
        },
        text=gender_revenue["Total Revenue"].apply(lambda x: f'₹{x:,.0f}'),
        template="plotly_white"
    )
    fig_gender.update_layout(xaxis_title=None, yaxis_title="Total Revenue (₹)")
    colC.plotly_chart(fig_gender, use_container_width=True)

    # Orders by Hour
    hour_counts = df_filtered["Order Hour"].value_counts().sort_index().reset_index()
    hour_counts.columns = ["Hour", "Order Count"]
    fig_hour = px.line(
        hour_counts,
        x="Hour",
        y="Order Count",
        title="Order Volume by Hour of Day",
        markers=True,
        template="plotly_white"
    )
    fig_hour.update_layout(
        xaxis_title="Hour of Day (24hr)",
        yaxis_title="Order Count",
        xaxis={"tickmode": "array", "tickvals": list(range(24))},
    )
    colD.plotly_chart(fig_hour, use_container_width=True)

    st.markdown("---")

    # --- Raw Data Table ---
    st.header("🗃️ Combined Raw Data Table")
    
    # Build display columns based on what's available
    display_cols = ['order_id']
    
    potential_cols = ['Salutation', 'Gender', 'state', 'City', 'Pin Code', 
                     'Total_Order_Value', 'Total_Items', 'Order Date']
    
    for col in potential_cols:
        if col in df_filtered.columns:
            display_cols.append(col)
    
    st.dataframe(df_filtered[display_cols].head(50))
    
    # Display data summary
    st.subheader("📋 Data Summary")
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Dataset Info:**")
        st.write(f"- Total records: {len(df_filtered):,}")
        st.write(f"- Unique orders: {df_filtered['order_id'].nunique():,}")
        st.write(f"- Date range: {df_filtered['Date'].min()} to {df_filtered['Date'].max()}")
    
    with col2:
        st.write("**Available Columns:**")
        st.write(", ".join(df_filtered.columns.tolist()))

except Exception as e:
    st.error(f"❌ An error occurred during data processing:")
    st.code(str(e))
    st.write("**Troubleshooting tips:**")
    st.write("1. Check that your CSV files have the expected column names")
    st.write("2. Ensure both files contain an 'order_id' or similar column")
    st.write("3. Verify that numeric columns contain valid numbers")
    st.write("4. Check that date columns are in a recognizable format")