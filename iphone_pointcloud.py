import plotly.express as px
from sklearn.preprocessing import MinMaxScaler
import pandas as pd
from iphone_data_scraper import get_iphone_data

def plot_pointcloud(df):
    # مقياس القيم لتكون بين 0 و 1
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(df[["Price_USD", "Average_Rating", "Review_Count"]])
    df_scaled = pd.DataFrame(scaled, columns=["Price", "Rating", "Reviews"])
    df_scaled["Model"] = df["Model"]

    # رسم Point Cloud ثلاثي الأبعاد
    fig = px.scatter_3d(
        df_scaled,
        x="Price",
        y="Rating",
        z="Reviews",
        color="Model",
        title="3D Point Cloud of iPhone Models",
        opacity=0.8
    )
    return fig

# ✅ تنفيذ مباشر عند التشغيل
if __name__ == "__main__":
    df = get_iphone_data()
    fig = plot_pointcloud(df)
    fig.show()
