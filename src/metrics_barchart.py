import matplotlib.pyplot as plt

# Define the metrics and their respective values
metrics = ['F1 Score', 'Recall', 'Precision', 'mAP50', 'mAP50-95', 'Accuracy']
values = [0.9530, 0.9537, 0.9524, 0.9794, 0.8658, 0.9530]

# Sort the metrics by importance based on our analysis (F1, Recall, Precision, mAP50, mAP50-95, Accuracy)
priority_order = ['F1 Score', 'Recall', 'Precision', 'mAP50', 'mAP50-95', 'Accuracy']
sorted_metrics = [metric for metric in priority_order if metric in metrics]
sorted_values = [values[metrics.index(metric)] for metric in sorted_metrics]

# Set up the plot
plt.figure(figsize=(10, 6))

# Create the bar plot with sorted data and light colors
bars = plt.bar(sorted_metrics, sorted_values, color=['lightblue', 'lightcoral', 'lightgreen', 'thistle', 'lightsalmon', 'wheat'])

# Add text labels inside the bars, near the top
for i, bar in enumerate(bars):
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval - 0.05, f'{yval:.3f}', ha='center', va='center', fontsize=12, color='black')

# Label the axes and the title
plt.xlabel('Metrics', fontsize=14)
plt.ylabel('Values', fontsize=14)
plt.title('Performance Metrics', fontsize=16, fontweight='bold')

# Remove gridlines
plt.grid(False)

# Adjust the x-axis labels to avoid overlap by rotating the labels more
plt.xticks(rotation=45, ha='right', fontsize=12)

# Display the chart
plt.tight_layout()  # Ensure labels fit within the figure
plt.show()
