"""Submit a compiled pipeline package to Kubeflow Pipelines and wait for the run to finish.

Run by the Airflow DAG with the Python of the dedicated KFP virtual environment, because kfp's
dependencies (protobuf 6, urllib3 2.8) are incompatible with Airflow's own pinned set:

    python -m pipelines.kubeflow.submit_run --package artifacts/sentiment_retraining.yaml \
        --host http://host.docker.internal:8081 --mlflow-tracking-uri http://host.docker.internal:5000

Exit code 0 means the run SUCCEEDED; anything else means it did not.
"""
import argparse
import sys

EXPERIMENT_NAME = "sentiment-retraining"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Submit a KFP package and wait for it to finish.")
    parser.add_argument("--package", required=True, help="compiled pipeline YAML")
    parser.add_argument("--host", required=True, help="KFP API/UI endpoint")
    parser.add_argument("--mlflow-tracking-uri", required=True)
    parser.add_argument("--model-family", default="baseline", choices=["baseline", "huggingface"])
    parser.add_argument("--timeout", type=int, default=60 * 60, help="seconds to wait for the run")
    args = parser.parse_args(argv)

    import kfp  # imported here so --help works, and tests can substitute a fake module

    client = kfp.Client(host=args.host)
    run = client.create_run_from_pipeline_package(
        args.package,
        arguments={"model_family": args.model_family, "mlflow_tracking_uri": args.mlflow_tracking_uri},
        experiment_name=EXPERIMENT_NAME,
    )
    print(f"Submitted Kubeflow run {run.run_id}", flush=True)
    completed = client.wait_for_run_completion(run.run_id, timeout=args.timeout)
    print(f"Kubeflow run {run.run_id} finished with state {completed.state}", flush=True)
    return 0 if completed.state == "SUCCEEDED" else 1


if __name__ == "__main__":
    sys.exit(main())
