import argparse

from demos.common import demo_session
from demos.demo1_churn_pipeline import run_demo1
from demos.demo2_customer_segmentation import run_demo2
from demos.demo3_nlp_ticket_triage import run_demo3


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the short Spark ML demos.")
    parser.add_argument("--only", type=int, choices=(1, 2, 3), help="Run one demo")
    args = parser.parse_args()
    demos = (run_demo1, run_demo2, run_demo3)
    selected = demos if args.only is None else (demos[args.only - 1],)

    with demo_session() as spark:
        for run in selected:
            run(spark)
