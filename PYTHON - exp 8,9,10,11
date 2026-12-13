#exp 8

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from google.colab import files

# Upload CSV file
uploaded = files.upload()

df = pd.read_csv("experiment_8_student_performance.csv")

print("----- ORIGINAL DATASET -----")
print(df.head())

print("\nDataset Shape:", df.shape)

# Check missing values
print("\n----- MISSING VALUES -----")
print(df.isnull().sum())

print("\nDuplicate Records:", df.duplicated().sum())

# Handle missing numerical values
num_cols = df.select_dtypes(include=np.number).columns

for col in num_cols:
    df[col] = df[col].fillna(df[col].median())

# Handle missing categorical values
cat_cols = df.select_dtypes(include="object").columns

for col in cat_cols:
    if not df[col].mode().empty:
        df[col] = df[col].fillna(df[col].mode()[0])

# Remove duplicate records
df.drop_duplicates(inplace=True)

# Calculate average score
df["Average_Score"] = df[
    ["Assignment_Score", "Exam_Score"]
].mean(axis=1)

# Classify student performance
df["Performance"] = pd.cut(
    df["Average_Score"],
    bins=[-1, 50, 70, 85, 100],
    labels=[
        "Needs Improvement",
        "Average",
        "Good",
        "Excellent"
    ]
)

print("\n----- CLEANED DATASET -----")
print(df.head(10))

print("\nCleaned Dataset Shape:", df.shape)

# Statistical analysis
print("\n----- STATISTICAL SUMMARY -----")
print(df.describe().round(2))

# Department-wise analysis
dept_analysis = df.groupby(
    "Department"
)["Exam_Score"].mean()

print("\n----- DEPARTMENT-WISE AVERAGE -----")
print(dept_analysis.round(2))

# Performance distribution
print("\n----- PERFORMANCE DISTRIBUTION -----")
print(df["Performance"].value_counts())

# Visualization 1: Department-wise average score
plt.figure(figsize=(8, 5))

dept_analysis.plot(
    kind="bar",
    color="skyblue",
    edgecolor="black"
)

plt.title("Department-wise Average Exam Score")
plt.xlabel("Department")
plt.ylabel("Average Exam Score")
plt.xticks(rotation=0)
plt.grid(axis="y", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()

# Visualization 2: Student performance distribution
plt.figure(figsize=(8, 5))

df["Performance"].value_counts().plot(
    kind="bar",
    color="orange",
    edgecolor="black"
)

plt.title("Student Performance Distribution")
plt.xlabel("Performance Category")
plt.ylabel("Number of Students")
plt.xticks(rotation=15)
plt.grid(axis="y", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()

# Save cleaned dataset
df.to_csv("cleaned_student_performance.csv", index=False)

print("\nData Cleaning and EDA Completed Successfully!")
-----------------------------------------------------------------------------------------------------------------------------
#exp 9

import pandas as pd
import matplotlib.pyplot as plt
from google.colab import files

# Upload CSV file
uploaded = files.upload()

# Read dataset
df = pd.read_csv("experiment_9_retail_sales.csv")

# Convert Date column into datetime format
df["Date"] = pd.to_datetime(df["Date"])

# Calculate Revenue
df["Revenue"] = df["Units_Sold"] * df["Unit_Price"]

# Display original dataset
print("----- RETAIL SALES DATASET -----")
print(df.head())

# Total sales analysis
print("\nTotal Units Sold:", df["Units_Sold"].sum())

print("Total Revenue: Rs.", df["Revenue"].sum())

# Monthly revenue analysis
monthly_sales = df.groupby(
    df["Date"].dt.to_period("M")
)["Revenue"].sum()

print("\n----- MONTHLY REVENUE -----")
print(monthly_sales)

# Category-wise revenue analysis
category_sales = df.groupby(
    "Category"
)["Revenue"].sum()

print("\n----- CATEGORY-WISE REVENUE -----")
print(category_sales)

# Region-wise revenue analysis
region_sales = df.groupby(
    "Region"
)["Revenue"].sum()

print("\n----- REGION-WISE REVENUE -----")
print(region_sales)


# Visualization 1: Monthly Revenue Line Chart
plt.figure(figsize=(9, 5))

plt.plot(
    monthly_sales.index.astype(str),
    monthly_sales.values,
    marker="o",
    linewidth=2,
    label="Monthly Revenue"
)

plt.title("Monthly Retail Revenue")
plt.xlabel("Month")
plt.ylabel("Revenue (Rs.)")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()


# Visualization 2: Category-wise Bar Chart
plt.figure(figsize=(8, 5))

category_sales.plot(
    kind="bar",
    color="lightgreen",
    edgecolor="black"
)

plt.title("Category-wise Revenue Comparison")
plt.xlabel("Product Category")
plt.ylabel("Revenue (Rs.)")
plt.xticks(rotation=0)
plt.grid(axis="y", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()


# Visualization 3: Region-wise Pie Chart
plt.figure(figsize=(7, 7))

plt.pie(
    region_sales,
    labels=region_sales.index,
    autopct="%1.1f%%",
    startangle=90
)

plt.title("Region-wise Revenue Distribution")
plt.tight_layout()
plt.show()


# Visualization 4: Units Sold vs Revenue
plt.figure(figsize=(8, 5))

plt.scatter(
    df["Units_Sold"],
    df["Revenue"],
    color="red",
    marker="o"
)

plt.title("Units Sold vs Revenue")
plt.xlabel("Units Sold")
plt.ylabel("Revenue (Rs.)")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()


print("\nData Visualization Completed Successfully!")

# Download the results as CSV

df.to_csv("experiment_9_retail_sales_output.csv", index=False)
files.download("experiment_9_retail_sales_output.csv")
-----------------------------------------------------------------------------------------------------------------------------
#exp 10

import pandas as pd
from google.colab import files

# Upload the input CSV file
uploaded = files.upload()

# Read CSV file
df = pd.read_csv("experiment_10_prompt_evaluation.csv")


# Function to evaluate prompt
def evaluate_prompt(prompt):

    text = prompt.lower()

    features = {
        "Role": any(word in text for word in ["act as", "you are"]),

        "Context": any(word in text for word in [
            "student", "manager", "college", "project", "report"
        ]),

        "Clear task": any(word in text for word in [
            "explain", "draft", "review", "summarize", "compare"
        ]),

        "Constraints": any(word in text for word in [
            "words", "bullet", "under", "three", "five"
        ]),

        "Output format": any(word in text for word in [
            "table", "subject", "bullet points", "example"
        ])
    }

    return sum(features.values()), features


# Evaluate each prompt
print("----- PROMPT DESIGN AND EVALUATION -----")

for _, row in df.iterrows():

    weak_score, _ = evaluate_prompt(row["Weak_Prompt"])

    improved_score, features = evaluate_prompt(row["Improved_Prompt"])

    print(f"\nPrompt ID: {row['Prompt_ID']} | Task: {row['Task']}")

    print(f"Weak prompt score : {weak_score}/5")

    print(f"Improved prompt score : {improved_score}/5")

    print("Satisfied features :", ", ".join(
        k for k, v in features.items() if v
    ))

    print("Evaluation :", "Improved" if improved_score > weak_score
          else "Needs review")


# Calculate scores for all rows
df["Weak_Score"] = df["Weak_Prompt"].apply(
    lambda x: evaluate_prompt(x)[0]
)

df["Improved_Score"] = df["Improved_Prompt"].apply(
    lambda x: evaluate_prompt(x)[0]
)


# Overall summary
print("\n----- OVERALL SUMMARY -----")

print("Average weak prompt score :",
      round(df["Weak_Score"].mean(), 2))

print("Average improved prompt score:",
      round(df["Improved_Score"].mean(), 2))


print("\nEvaluation completed. This is a rule-based prompt-quality checklist, not an LLM evaluation.")
-----------------------------------------------------------------------------------------------------------------------------
#exp 11

import pandas as pd
from google.colab import files

# Upload CSV file
uploaded = files.upload()

# Read CSV file
df = pd.read_csv("experiment_11_prompting_techniques.csv")

# Define positive and negative words
positive_words = {
    "quick", "perfectly", "excellent", "helpful",
    "love", "early", "great"
}

negative_words = {
    "poor", "dull", "stopped", "broken",
    "slow", "unavailable"
}

# Sentiment analysis function
def sentiment_demo(sentence):
    words = set(
        sentence.lower().replace(".", "").replace(",", "").split()
    )

    score = len(words & positive_words) - len(words & negative_words)

    if score > 0:
        return "Positive"
    elif score < 0:
        return "Negative"
    else:
        return "Neutral"


# Construct prompt based on technique
def construct_prompt(row):
    role = row["Role"]
    task = row["Task"]
    text = row["Input_Text"]
    technique = row["Technique"]

    if technique == "Zero-Shot":
        return f"You are a {role}. {task}: {text}"

    elif technique == "One-Shot":
        return (
            f"You are a {role}. {task}. Example: "
            f"{row['Example_Input']} -> {row['Example_Output']}. "
            f"New input: {text}"
        )

    elif technique == "Few-Shot":
        return (
            f"You are a {role}. {task}. Examples: "
            "Excellent service -> Positive; "
            "Poor quality -> Negative. "
            f"New input: {text}"
        )

    else:
        return f"Act as a {role}. {task}: {text}"


# Display results
print("----- ROLE-BASED AND EXAMPLE-BASED PROMPTING -----")

for _, row in df.iterrows():

    prompt = construct_prompt(row)

    if "sentiment" in row["Task"].lower():
        response = sentiment_demo(row["Input_Text"])

    elif "priority" in row["Task"].lower():
        response = (
            "High"
            if "unavailable" in row["Input_Text"].lower()
            else "Low"
        )

    else:
        response = (
            "Suggested rewrite: Please share the project file "
            "at your earliest convenience."
        )

    print(f"\nID: {row['Example_ID']} | Technique: {row['Technique']}")
    print("Constructed prompt:", prompt)
    print("Python demonstration response:", response)

print("\nDemonstration completed.")
print("Responses use predefined Python rules, not a live LLM.")
----------------------------------------------------------------------------------------------------------------------------
