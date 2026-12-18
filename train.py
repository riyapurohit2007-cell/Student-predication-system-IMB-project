"""Train student performance models on student_data.csv and print evaluation metrics."""

from pathlib import Path

from ml_model import train_and_save


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    csv_path = base_dir / "student_data.csv"
    artifact_path = base_dir / "model_artifacts.json"

    bundle = train_and_save(csv_path=csv_path, artifact_path=artifact_path)
    summary = bundle["dataset_summary"]

    print(
        f"Dataset: {summary['total_students']} students | "
        f"Avg G3: {summary['avg_g3']}/20 | "
        f"Range: {summary['min_g3']}-{summary['max_g3']} | "
        f"Pass rate: {summary['pass_rate']}%"
    )
    print("-" * 64)

    for mode, model in bundle["models"].items():
        m = model["metrics"]
        print(
            f"Model '{mode}' (alpha={model['alpha']}, "
            f"train={model['train_size']}, test={model['test_size']}):"
        )
        print(
            f"  MAE={m['mae']}  RMSE={m['rmse']}  R2={m['r2']}  "
            f"Pass/Fail Acc={round(m['pass_accuracy'] * 100, 1)}%"
        )
        top_names = ", ".join(
            f"{item['feature']}({item['weight']:+.2f})"
            for item in model["top_features"][:5]
        )
        print(f"  Top features: {top_names}")
        print()

    print(f"Saved trained models to {artifact_path}")


if __name__ == "__main__":
    main()
