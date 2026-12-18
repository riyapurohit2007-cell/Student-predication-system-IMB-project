"""CLI script to predict a student's final grade (G3) from saved model artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ml_model import load_artifacts, load_dataset, predict_student, train_and_save

DEFAULT_STUDENT = {
    "school": "GP",
    "sex": "F",
    "age": 17,
    "address": "U",
    "famsize": "GT3",
    "Pstatus": "T",
    "Medu": 3,
    "Fedu": 3,
    "Mjob": "services",
    "Fjob": "other",
    "reason": "course",
    "guardian": "mother",
    "traveltime": 1,
    "studytime": 2,
    "failures": 0,
    "schoolsup": "no",
    "famsup": "yes",
    "paid": "no",
    "activities": "yes",
    "nursery": "yes",
    "higher": "yes",
    "internet": "yes",
    "romantic": "no",
    "famrel": 4,
    "freetime": 3,
    "goout": 3,
    "Dalc": 1,
    "Walc": 1,
    "health": 4,
    "absences": 4,
    "G1": 12,
    "G2": 13,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict student final grade (G3).")
    parser.add_argument(
        "--mode",
        choices=["with_grades", "early_warning"],
        default="with_grades",
        help="Prediction mode: with_grades (uses G1 & G2) or early_warning (no prior grades).",
    )
    parser.add_argument(
        "--row",
        type=int,
        default=None,
        help="Optional 0-based row index from student_data.csv to predict and compare with actual G3.",
    )
    parser.add_argument(
        "--json-input",
        type=str,
        default=None,
        help="Optional JSON string of student attributes (merged over defaults).",
    )
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    artifact_path = base_dir / "model_artifacts.json"
    if not artifact_path.exists():
        bundle = train_and_save(base_dir / "student_data.csv", artifact_path)
    else:
        bundle = load_artifacts(artifact_path)

    student = dict(DEFAULT_STUDENT)
    actual_g3 = None

    if args.row is not None:
        rows = load_dataset(base_dir / "student_data.csv")
        if args.row < 0 or args.row >= len(rows):
            raise SystemExit(f"Row index {args.row} out of range (0..{len(rows) - 1}).")
        student = dict(rows[args.row])
        actual_g3 = student.get("G3")

    if args.json_input:
        student.update(json.loads(args.json_input))

    result = predict_student(student, bundle, mode=args.mode)
    print(f"Mode         : {result['mode']}")
    print(f"Predicted G3 : {result['predicted_g3']} / 20")
    print(f"Status       : {result['pass_fail']} ({result['grade_band']})")
    if actual_g3 is not None:
        print(f"Actual G3    : {actual_g3} / 20")
    print("Top drivers  :")
    for item in result["top_factors"]:
        print(f"  {item['feature']:<18} {item['contribution']:+.3f}")


if __name__ == "__main__":
    main()
