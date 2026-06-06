import streamlit as st
import pandas as pd
import plotly.express as px
import numpy as np

DATA_URL = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"

st.set_page_config(page_title="Data Storytelling App | Titanic", layout="wide")

@st.cache_data
def load_data():
    return pd.read_csv(DATA_URL)

def clean(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d.columns = [c.strip().title() for c in d.columns]
    d["Embarked"] = d["Embarked"].fillna(d["Embarked"].mode(dropna=True)[0])
    d["Age"] = d["Age"].fillna(d["Age"].median())
    d["Fare"] = d["Fare"].fillna(d["Fare"].median())
    d = d.drop(columns=["Cabin"])
    d["FamilySize"] = d["Sibsp"] + d["Parch"] + 1
    return d

def fmt_pct(x):
    return f"{x*100:.1f}%"

def main():
    st.title("Data Storytelling App — Why Some Titanic Passengers Survived")
    st.caption("A narrative journey from introduction to exploration, findings, and recommendations.")

    df = clean(load_data())

    st.info(
        "The Titanic dataset records passenger demographics, ticket class, fare, port of embarkation, and survival outcome. "
        "This app turns that tabular data into a story about who survived, who did not, and which patterns matter most."
    )

    left, right = st.columns([1.05, 0.95])
    with left:
        st.subheader("Dataset Introduction")
        st.write(
            "We examine the relationship between survival and core features such as sex, class, age, fare, family size, "
            "and embarkation port. The primary question is whether access, demographics, and travel context influenced survival."
        )
        st.dataframe(df.head(10), use_container_width=True)
    with right:
        st.subheader("Dataset Snapshot")
        snapshot = pd.DataFrame(
            {
                "Metric": ["Rows", "Columns", "Survival Rate", "Mean Age", "Mean Fare"],
                "Value": [
                    df.shape[0],
                    df.shape[1],
                    fmt_pct(df["Survived"].mean()),
                    f"{df['Age'].mean():.1f}",
                    f"{df['Fare'].mean():.2f}",
                ],
            }
        )
        st.dataframe(snapshot, hide_index=True, use_container_width=True)

    st.subheader("Exploratory Data Analysis (EDA)")
    e1, e2 = st.columns(2)
    with e1:
        st.write("Missing values after cleaning")
        st.bar_chart(df.isna().sum().sort_values(ascending=False))
    with e2:
        st.write("Survival rate by sex")
        sex_rate = df.groupby("Sex", as_index=False)["Survived"].mean()
        sex_rate["Survival Rate"] = sex_rate["Survived"] * 100
        st.plotly_chart(px.bar(sex_rate, x="Sex", y="Survival Rate", text="Survival Rate", title="Survival Rate by Sex"), use_container_width=True)

    e3, e4 = st.columns(2)
    with e3:
        class_rate = df.groupby("Pclass", as_index=False)["Survived"].mean()
        class_rate["Survival Rate"] = class_rate["Survived"] * 100
        st.plotly_chart(px.line(class_rate, x="Pclass", y="Survival Rate", markers=True, title="Survival Rate by Passenger Class"), use_container_width=True)
    with e4:
        st.plotly_chart(px.histogram(df, x="Age", color="Survived", nbins=30, barmode="overlay", title="Age Distribution and Survival"), use_container_width=True)

    st.subheader("Visualizations")
    v1, v2 = st.columns(2)
    with v1:
        family = df.groupby("FamilySize", as_index=False)["Survived"].mean()
        family["Survival Rate"] = family["Survived"] * 100
        st.plotly_chart(px.bar(family, x="FamilySize", y="Survival Rate", title="Survival Rate by Family Size"), use_container_width=True)
    with v2:
        emb = df.groupby(["Embarked", "Survived"]).size().reset_index(name="Count")
        st.plotly_chart(px.bar(emb, x="Embarked", y="Count", color="Survived", barmode="group", title="Survival by Embarkation Port"), use_container_width=True)

    v3, v4 = st.columns(2)
    with v3:
        st.plotly_chart(px.box(df, x="Pclass", y="Fare", color="Survived", title="Fare by Class and Survival"), use_container_width=True)
    with v4:
        corr = df.select_dtypes(include=np.number).corr(numeric_only=True)
        st.plotly_chart(px.imshow(corr, text_auto=True, aspect="auto", title="Correlation Heatmap"), use_container_width=True)

    st.subheader("Insights and Findings")
    insights = [
        f"Women survived at a much higher rate than men ({fmt_pct(df.groupby('Sex')['Survived'].mean().loc['female'])} vs {fmt_pct(df.groupby('Sex')['Survived'].mean().loc['male'])}).",
        f"First-class passengers had the strongest survival rate, while third-class passengers were at a disadvantage.",
        f"Age matters, but the sex/class signal is stronger than age alone.",
        f"Passengers traveling with very large families tended to do worse than those traveling in small groups.",
        f"Fare acts as a proxy for access: higher fares are associated with better outcomes."
    ]
    for item in insights:
        st.markdown(f"- {item}")

    st.subheader("Final Conclusion / Recommendations")
    st.write(
        "The data suggests that social class and sex were the dominant survival predictors in this dataset. "
        "For future analytical work, a predictive model should incorporate engineered features such as family size, title extraction, and cabin availability. "
        "Operationally, this pattern highlights how resource allocation and priority access shaped outcomes."
    )

if __name__ == "__main__":
    main()
