# 🛒 Customer Segmentation

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange?logo=scikit-learn&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

Customer Segmentation project using KMeans clustering to identify distinct customer groups based on their annual income and spending behavior. This helps businesses understand their customer base and tailor marketing strategies.

## 📊 Dataset

- **Source:** Mall Customers Dataset
- **Features:** Annual Income (k$), Spending Score (1-100)
- **Records:** 200 customers

## 🔧 Project Pipeline

1. **Data Loading** — Load the Mall Customers dataset
2. **Preprocessing** — Handle missing values, select features, standardize using StandardScaler
3. **Elbow Method** — Determine optimal number of clusters (k=5)
4. **KMeans Clustering** — Train KMeans with 5 clusters
5. **Visualization** — Plot customer segments and elbow curve
6. **Analysis** — Generate cluster summary statistics

## 📈 Results

### Elbow Method - Finding Optimal K
![Elbow Method](images/elbow_method.png)

### Customer Segments Visualization
![Customer Segments](images/customer_segments.png)

### Cluster Summary

| Cluster | Avg Annual Income (k$) | Avg Spending Score |
|---------|------------------------|--------------------|
| 0       | 30.25                  | 66.16              |
| 1       | 107.92                 | 4.41               |
| 2       | 61.51                  | 42.34              |
| 3       | 84.55                  | 26.83              |
| 4       | 37.92                  | 50.91              |

## 🚀 How to Run

```bash
# Install dependencies
pip install -r requirements.txt

# Run the segmentation
python customer_segmentation.py
```

## 📁 Project Structure

```
├── customer_segmentation.py  # Main clustering script
├── Mall_Customers.csv        # Customer dataset
├── segmented_customers.csv   # Output with cluster labels
├── requirements.txt          # Python dependencies
├── images/                   # Visualization outputs
│   ├── elbow_method.png
│   └── customer_segments.png
└── README.md
```

## 🛠️ Technologies Used

- **Python** — Core programming language
- **Pandas** — Data manipulation
- **NumPy** — Numerical computing
- **scikit-learn** — Machine learning (KMeans Clustering, StandardScaler)
- **Matplotlib** — Data visualization
