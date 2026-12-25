# Mathematics & Statistics for Machine Learning – Study-Time Statistics

## Project overview

This project demonstrates core mathematics and statistics concepts used in
machine learning through a small synthetic dataset. It covers descriptive
statistics, vector operations, covariance, correlation, outlier analysis,
constant-vector handling, and gradient descent.

## Dataset

The project uses eight paired observations:

- `study_hours = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]`
- `quiz_marks = [42, 48, 55, 62, 68, 74, 81, 88]`

**Data provenance:** Self-created synthetic sample of eight paired observations.
No external dataset is used.

## Folder structure

```text
study-time-statistics/
├── study_time_statistics.py
├── requirements.txt
├── README.md
├── walkthrough/
│   └── reproduce_sample_walkthrough.py
└── outputs/
    ├── study_time_data.csv
    ├── results.json
    ├── actual_output.txt
    └── loss_vs_iteration.png
```

## Requirements and execution

Python 3.9 or newer is recommended.

```bash
pip install -r requirements.txt
python study_time_statistics.py
```

The script generates the CSV dataset, JSON calculations, and gradient-descent
loss plot in the `outputs/` folder.

To run the separate sample walkthrough:

```bash
python walkthrough/reproduce_sample_walkthrough.py
```

## Calculations included

1. Mean and median for study hours and quiz marks.
2. Population variance (`ddof=0`) and sample variance (`ddof=1`).
3. Population and sample standard deviations.
4. Dot product of `[1, 2, 3]` and `[4, 5, 6]`.
5. Sample covariance and Pearson correlation for the paired observations.
6. Outlier experiment replacing `5.0` study hours with `25.0`.
7. Constant-vector test using `[5, 5, 5, 5, 5, 5, 5, 5]`.
8. Linear-regression gradient descent with learning rates `0.01` and `0.1`,
   comparing mean squared error over 1,000 iterations.

## Implementation details

- Population variance divides by `N`; sample variance divides by `N - 1`.
- Gradient descent uses univariate linear regression with mean squared error
  (MSE) as its objective function.
- Study hours and quiz marks are standardized before gradient descent so the
  two learning rates can be compared on a stable scale.
- The constant-vector test avoids division by zero. Correlation is undefined
  when either variable has zero standard deviation.
- Correlation measures association; it does not establish causation.

## Key observations

- The synthetic study-hours and quiz-mark values show a strong positive
  association.
- Replacing one study-hours value with a much larger outlier increases the
  mean and population variance substantially; the median is less affected.
- A constant vector has zero standard deviation, so a correlation calculation
  involving it is undefined.
- On this standardized dataset, the learning rate `0.1` reduces loss faster
  than `0.01`. See `outputs/loss_vs_iteration.png` and `outputs/results.json`
  for the calculated values.
