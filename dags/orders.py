import os
from datetime import datetime

from airflow import DAG
from airflow.operators.bash import BashOperator

root = os.environ.get("ORDER_HOME", "/opt/orders")

with DAG("orders", start_date=datetime(2025, 1, 1), schedule=None, catchup=False,
         max_active_runs=1, params={"model": "forest"}) as dag:

    def task(step):
        return BashOperator(
            task_id=step,
            cwd=root,
            env={"MODEL": "{{ params.model }}"},
            append_env=True,
            bash_command='set -e; case "$MODEL" in baseline|forest|dummy) ;; *) exit 2 ;; esac; '
                         + '.venv/bin/python pipeline.py ' + step + ' "$MODEL"',
        )

    task("prepare") >> task("evaluate") >> task("validate") >> task("publish")
