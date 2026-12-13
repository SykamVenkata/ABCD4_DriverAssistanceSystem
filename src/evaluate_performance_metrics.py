import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score

# Load the CSV file
df = pd.read_csv('results.csv')

# Check if the required columns are present
required_columns = [
    'metrics/precision(B)', 'metrics/recall(B)', 'metrics/mAP50(B)', 
    'metrics/mAP50-95(B)', 'val/box_loss', 'val/cls_loss', 'val/dfl_loss'
]

# Check if the columns are in the DataFrame
missing_columns = [col for col in required_columns if col not in df.columns]
if missing_columns:
    print(f"Missing columns: {missing_columns}")
else:
    print("All required columns are present")

# Check for NaN values and fill them if necessary
df[['metrics/precision(B)', 'metrics/recall(B)']] = df[['metrics/precision(B)', 'metrics/recall(B)']].fillna(0)

# Calculate F1 Score based on precision and recall
df['f1_score'] = 2 * (df['metrics/precision(B)'] * df['metrics/recall(B)']) / (df['metrics/precision(B)'] + df['metrics/recall(B)'])

# Calculate Accuracy (if possible) - you can replace the logic here based on your requirements
df['accuracy'] = (df['metrics/precision(B)'] + df['metrics/recall(B)']) / 2  # Approximation of accuracy

# Now, calculate other performance metrics like Precision, Recall, etc.
# Assuming that 'metrics/precision(B)' and 'metrics/recall(B)' are already given as values, 
# you can use them directly or compute them from ground truth if available.

# Here's a sample of calculating accuracy using the confusion matrix if ground truth and predictions are available
# This part is commented because you don't have ground truth values here:
# true_labels = df['true_labels']  # Your ground truth values
# predictions = df['predictions']  # Your predicted values
# accuracy = accuracy_score(true_labels, predictions)

# Create a summary of the metrics
metrics_summary = {
    'F1 Score': df['f1_score'].mean(),
    'Average Precision': df['metrics/precision(B)'].mean(),
    'Average Recall': df['metrics/recall(B)'].mean(),
    'Average mAP50': df['metrics/mAP50(B)'].mean(),
    'Average mAP50-95': df['metrics/mAP50-95(B)'].mean(),
    'Average Accuracy': df['accuracy'].mean()
}

# Display the results summary
print("Performance Metrics Summary:")
for metric, value in metrics_summary.items():
    print(f"{metric}: {value:.4f}")

# Optionally, save the results to a new CSV file for documentation
df.to_csv('metrics_results_summary.csv', index=False)

