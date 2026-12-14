"""
Walkthrough reproduction for the sample inputs visible in the Week 02 task.
This is a self-contained walkthrough because the separate Sheet 3 material
was not included with the screenshots.
"""
import numpy as np

study_hours = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0])
quiz_marks = np.array([42, 48, 55, 62, 68, 74, 81, 88])

print("Study hours:", study_hours)
print("Quiz marks:", quiz_marks)
print("Study-hours mean:", np.mean(study_hours))
print("Study-hours median:", np.median(study_hours))
print("Study-hours population variance:", np.var(study_hours, ddof=0))
print("Study-hours sample variance:", np.var(study_hours, ddof=1))
print("Dot product:", np.dot([1, 2, 3], [4, 5, 6]))
print("Sample covariance:", np.cov(study_hours, quiz_marks, ddof=1)[0, 1])
print("Correlation:", np.corrcoef(study_hours, quiz_marks)[0, 1])
