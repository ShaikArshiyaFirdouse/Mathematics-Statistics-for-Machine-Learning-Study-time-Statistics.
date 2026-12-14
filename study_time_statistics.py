"""
Week 02: Mathematics & Statistics for Machine Learning
Study-time statistics practical assignment.

Run from this folder:
    pip install -r requirements.txt
    python study_time_statistics.py

The script creates/refreshes the files in outputs/.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# Eight synthetic paired observations from the assignment screenshot.
study_hours = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0])
quiz_marks = np.array([42, 48, 55, 62, 68, 74, 81, 88], dtype=float)

def descriptive_statistics(values):
    """Return descriptive statistics with population/sample conventions."""
    return {
        "count": int(values.size),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "population_variance_ddof_0": float(np.var(values, ddof=0)),
        "sample_variance_ddof_1": float(np.var(values, ddof=1)),
        "population_standard_deviation": float(np.std(values, ddof=0)),
        "sample_standard_deviation": float(np.std(values, ddof=1)),
    }

def gradient_descent(x, y, learning_rate, iterations=1000):
    """Fit y = weight*x + bias by minimizing mean squared error."""
    weight, bias = 0.0, 0.0
    losses = []
    n = len(x)

    for _ in range(iterations):
        predictions = weight * x + bias
        errors = predictions - y
        losses.append(float(np.mean(errors ** 2)))

        # Derivatives of MSE with respect to weight and bias.
        dw = (2 / n) * np.sum(errors * x)
        db = (2 / n) * np.sum(errors)
        weight -= learning_rate * dw
        bias -= learning_rate * db

    final_predictions = weight * x + bias
    final_mse = float(np.mean((final_predictions - y) ** 2))
    return weight, bias, losses, final_mse

def safe_pearson_correlation(a, b):
    """Return None rather than divide by zero for a constant vector."""
    if np.std(a, ddof=0) == 0 or np.std(b, ddof=0) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])

def main():
    # 1. Save the paired synthetic dataset.
    pd.DataFrame({
        "study_hours": study_hours,
        "quiz_marks": quiz_marks
    }).to_csv(OUTPUT_DIR / "study_time_data.csv", index=False)

    # 2. Descriptive statistics.
    stats = {
        "study_hours": descriptive_statistics(study_hours),
        "quiz_marks": descriptive_statistics(quiz_marks),
    }

    # 3. Dot product for two small vectors.
    vector_a = np.array([1, 2, 3], dtype=float)
    vector_b = np.array([4, 5, 6], dtype=float)
    dot_product = float(np.dot(vector_a, vector_b))

    # 4. Sample covariance and Pearson correlation for paired observations.
    covariance_matrix = np.cov(study_hours, quiz_marks, ddof=1)
    sample_covariance = float(covariance_matrix[0, 1])
    correlation = safe_pearson_correlation(study_hours, quiz_marks)

    # 5. Outlier test: replace the final study-hour value 5.0 with 25.0.
    outlier_hours = study_hours.copy()
    outlier_hours[-1] = 25.0
    outlier_test = {
        "original_mean": float(np.mean(study_hours)),
        "outlier_mean": float(np.mean(outlier_hours)),
        "original_median": float(np.median(study_hours)),
        "outlier_median": float(np.median(outlier_hours)),
        "original_population_variance": float(np.var(study_hours, ddof=0)),
        "outlier_population_variance": float(np.var(outlier_hours, ddof=0)),
    }

    # 6. Constant-vector test: standard deviation is zero; correlation is undefined.
    constant_vector = np.full(8, 5.0)
    constant_test = {
        "population_standard_deviation": float(np.std(constant_vector, ddof=0)),
        "correlation_with_study_hours": safe_pearson_correlation(
            constant_vector, study_hours
        ),
        "note": "Correlation is undefined for a constant vector; division by zero is avoided.",
    }

    # 7. Gradient descent comparison.
    # Standardize x and y so both requested learning rates are numerically stable.
    x_scaled = (study_hours - np.mean(study_hours)) / np.std(study_hours, ddof=0)
    y_scaled = (quiz_marks - np.mean(quiz_marks)) / np.std(quiz_marks, ddof=0)

    gradient_results = {}
    loss_curves = {}
    for learning_rate in (0.01, 0.1):
        weight, bias, losses, final_mse = gradient_descent(
            x_scaled, y_scaled, learning_rate, iterations=1000
        )
        key = str(learning_rate)
        gradient_results[key] = {
            "iterations": 1000,
            "final_weight": float(weight),
            "final_bias": float(bias),
            "final_mse": final_mse,
            "loss_at_iteration_1": losses[0],
            "loss_at_iteration_10": losses[9],
            "loss_at_iteration_100": losses[99],
        }
        loss_curves[learning_rate] = losses

    # 8. Store all calculated results.
    results = {
        **stats,
        "dot_product": {
            "vector_a": vector_a.tolist(),
            "vector_b": vector_b.tolist(),
            "result": dot_product,
        },
        "paired_statistics": {
            "sample_covariance": sample_covariance,
            "pearson_correlation": correlation,
            "interpretation": "Positive correlation is an association, not proof of causation.",
        },
        "outlier_test": outlier_test,
        "constant_vector_test": constant_test,
        "gradient_descent": {
            "objective": "Mean squared error for univariate linear regression",
            "input_scaling": "Both study hours and quiz marks are standardized",
            "learning_rates": gradient_results,
        },
        "variance_convention": "Population variance: ddof=0; sample variance: ddof=1.",
    }
    (OUTPUT_DIR / "results.json").write_text(
        json.dumps(results, indent=4), encoding="utf-8"
    )

    # 9. Plot loss against iteration for both learning rates.
    plt.figure(figsize=(9, 5.5))
    for learning_rate, losses in loss_curves.items():
        plt.plot(
            range(1, len(losses) + 1),
            losses,
            label=f"Learning rate = {learning_rate}"
        )
    plt.xlabel("Iteration")
    plt.ylabel("Mean Squared Error (MSE)")
    plt.title("Gradient Descent: Loss vs Iteration")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "loss_vs_iteration.png", dpi=160)
    plt.close()

    print("Week 02 calculations completed.")
    print(f"Mean study hours: {stats['study_hours']['mean']:.4f}")
    print(f"Median study hours: {stats['study_hours']['median']:.4f}")
    print(f"Dot product: {dot_product:.4f}")
    print(f"Sample covariance: {sample_covariance:.4f}")
    print(f"Correlation: {correlation:.4f}")
    for rate, values in gradient_results.items():
        print(f"Learning rate {rate}: final MSE = {values['final_mse']:.8f}")
    print(f"Outputs saved in: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
