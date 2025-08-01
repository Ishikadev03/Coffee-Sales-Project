import streamlit as st
import pandas as pd 
import matplotlib.pyplot as plt
from prophet import Prophet

st.set_page_config(page_title="Coffee Vending Sales Dashboard", layout="wide") 
st.title("☕ Coffee Vending Machine Sales Dashboard")

uploaded_file = st.file_uploader("Upload your coffee_sales.csv file", type="csv")

if uploaded_file: 
    df = pd.read_csv(uploaded_file)
else:
    st.stop()
df['datetime'] = pd.to_datetime(df['datetime'])
df['money'] = pd.to_numeric(df['money'], errors='coerce')
df.dropna(subset=['money'], inplace=True)


df['hour'] = df['datetime'].dt.hour
df['weekday'] = df['datetime'].dt.day_name()

st.subheader("🗂 Preview of Raw Data")
st.write(df.head())

daily_sales = df.resample('D', on='datetime')['money'].sum().reset_index()

st.subheader("📈 Daily Sales Trend")
fig1, ax1 = plt.subplots()
ax1.plot(daily_sales['datetime'], daily_sales['money'])
ax1.set_xlabel("Date")
ax1.set_ylabel("Total Sales (₹)")
st.pyplot(fig1)

st.subheader("🕒 Hourly Sales Pattern")
fig2, ax2 = plt.subplots()
df.boxplot(column='money', by='hour', ax=ax2)
plt.suptitle("")
ax2.set_title("Sales by Hour")
ax2.set_ylabel("Sales (₹)")
st.pyplot(fig2)

st.subheader("📅 Weekly Sales Pattern")
fig3, ax3 = plt.subplots()
order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
df.boxplot(column='money', by='weekday', ax=ax3, positions=range(len(order)))
plt.suptitle("")
ax3.set_title("Sales by Weekday")
ax3.set_ylabel("Sales (₹)")
st.pyplot(fig3)

st.subheader("🥤 Coffee Popularity")
coffee_counts = df['coffee_name'].value_counts()
st.bar_chart(coffee_counts)

st.subheader("🔮 Sales Forecast (Next 30 Days)")
prophet_df = daily_sales.rename(columns={"datetime": "ds", "money": "y"})

m = Prophet()
m.fit(prophet_df)

future = m.make_future_dataframe(periods=30)
forecast = m.predict(future)

fig4 = m.plot(forecast)
st.pyplot(fig4)

fig5 = m.plot_components(forecast)
st.pyplot(fig5)

st.subheader("🧑‍💼 Customer Purchase Insights")
customer_id = st.selectbox("Select Customer Card ID", df['card'].unique())

customer_data = df[df['card'] == customer_id]
st.write(f"Total Transactions: {customer_data.shape[0]}")
st.write(f"Total Spend: ₹{customer_data['money'].sum():.2f}")
st.write("Most Frequently Bought Coffee:")
st.write(customer_data['coffee_name'].value_counts().head(1))

st.line_chart(customer_data.resample('D', on='datetime')['money'].sum())