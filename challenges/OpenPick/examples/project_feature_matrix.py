"""Run with python -m examples.project_feature_matrix ARCHIVE."""

import argparse

from algorithms.feature_engineering_final import build_feature_matrix, load_project_features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    parser.add_argument("--mode", default="text_runtime")
    parser.add_argument("--missing", default="masked")
    args = parser.parse_args()
    features = load_project_features(args.archive)
    result = build_feature_matrix(features, args.mode, missing=args.missing)
    print(f"CSR {result.matrix.shape}, nnz={result.matrix.nnz}")
    print(f"First project: {result.projects[0]['full_name']}" if result.projects else "No eligible projects")


if __name__ == "__main__":
    main()
