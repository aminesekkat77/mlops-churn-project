from pathlib import Path

import pandas as pd
from evidently.metric_preset import DataDriftPreset
from evidently.report import Report


def main():
    reference = pd.read_csv("data/raw/churn.csv").drop(columns=["churn"])
    production = pd.read_csv("data/raw/churn_production_drifted.csv").drop(columns=["churn"])

    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=reference, current_data=production)
    output = Path("drift_report.html")
    report.save_html(str(output))
    print(f"Rapport HTML genere : {output}")

    dataset, columns = (metric["result"] for metric in report.as_dict()["metrics"])
    dataset_drift = dataset["dataset_drift"]
    drifted = dataset["number_of_drifted_columns"]
    count = dataset["number_of_columns"]
    print(f"Derive globale detectee : {dataset_drift} ({drifted}/{count} variables en derive)")
    for column, result in columns["drift_by_columns"].items():
        print(
            f"{column}: {result['stattest_name']} | score={result['drift_score']:.6g} "
            f"| seuil={result['stattest_threshold']:g} | derive={result['drift_detected']}"
        )
    if dataset_drift:
        print("ALERTE : Data Drift significatif detecte -> Reentrainement recommande")


if __name__ == "__main__":
    main()
