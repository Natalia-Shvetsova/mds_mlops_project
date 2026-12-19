"""Run from the project directory with Python 3.12 and Docker Desktop."""
import subprocess
from pathlib import Path

root = Path.cwd()
if not (root / "dags/orders.py").exists():
    raise SystemExit("Open the spec directory first")

script = r"""
set -euo pipefail
export ORDER_HOME=/tmp/orders
export AIRFLOW__CORE__DAGS_FOLDER=$ORDER_HOME/dags
export AIRFLOW__CORE__LOAD_EXAMPLES=False
export AIRFLOW__CORE__DAGS_ARE_PAUSED_AT_CREATION=False
export AIRFLOW__CORE__EXECUTOR=SequentialExecutor
export AIRFLOW__DATABASE__SQL_ALCHEMY_CONN=sqlite:////tmp/orders_airflow.db
mkdir -p "$ORDER_HOME"
cd "$ORDER_HOME"
cp /src/*.py /src/requirements*.txt /src/eval.jsonl .
cp -r /src/dags .
echo "Airflow: local model publication, no separate MLflow registry in Docker"
sed -i '/pipeline.py/s/"$MODEL"/"$MODEL" --local/' dags/orders.py
grep -- '--local' dags/orders.py
echo "Checking libraries from orders:v1..."
python -m venv --without-pip .venv
echo /opt/order_packages > .venv/lib/python3.12/site-packages/orders.pth
.venv/bin/python -c "import sklearn, numpy, pandas; print(sklearn.__version__, numpy.__version__, pandas.__version__)"
airflow db migrate
airflow tasks list orders --tree
for item in 1:forest 2:dummy 3:forest; do
    model=${item#*:}
    day=${item%:*}
    echo "RUN $day $model"
    if [ "$model" = dummy ]; then cp work/release.json /tmp/before.json; fi
    conf=$(printf '{"model":"%s"}' "$model")
    code=0
    airflow dags test orders "2026-01-0$day" --conf "$conf" 2>&1 | tee /tmp/run.log || code=$?

    python - "$model" "$day" <<'PY'
import sqlite3, sys
from pathlib import Path
db = sqlite3.connect('/tmp/orders_airflow.db')
runs = db.execute("select run_id,state from dag_run where dag_id='orders' order by execution_date").fetchall()
run, status = runs[-1]
tasks = dict(db.execute("select task_id,state from task_instance where dag_id='orders' and run_id=?", (run,)))
print(run, status, tasks, flush=True)
assert len(runs) == int(sys.argv[2])
assert tasks['prepare'] == tasks['evaluate'] == 'success'
if sys.argv[1] == 'dummy':
    assert status == 'failed' and tasks['validate'] == 'failed'
    assert tasks.get('publish') != 'success'
    assert 'BLOCKED: F1 below threshold' in Path('/tmp/run.log').read_text()
    assert Path('/tmp/before.json').read_bytes() == Path('work/release.json').read_bytes()
    print('BLOCKED: F1 below threshold. Release unchanged.')
else:
    assert status == 'success' and tasks['publish'] == tasks['validate'] == 'success'
    print(Path('work/release.json').read_text())
PY
    if [ "$model" != dummy ]; then test "$code" = 0; fi
done
echo "AIRFLOW OK: forest passed, dummy blocked, forest passed again"
"""
# Docker copies the packages from the image into a new empty volume.
import uuid
volume = "orders-libs-" + uuid.uuid4().hex
subprocess.run(["docker", "volume", "create", volume], check=True)
try:
    subprocess.run([
        "docker", "run", "--pull=never", "--rm", "--network=none",
        "-v", volume + ":/usr/local/lib/python3.12/site-packages",
        "--entrypoint", "python", "orders:v1", "-c",
        "import sklearn; print('Using orders:v1, sklearn', sklearn.__version__)"
    ], check=True)
    command = [
        "docker", "run", "--pull=never", "--rm", "-i", "--entrypoint", "bash",
        "-v", volume + ":/opt/order_packages:ro",
        "-v", f"{root}:/src:ro", "apache/airflow:2.11.0-python3.12", "-s"
    ]
    folder = root / "artifacts"
    folder.mkdir(exist_ok=True)
    with (folder / "airflow_offline.txt").open("w", encoding="utf-8") as log:
        with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT) as process:
            process.stdin.write(script.encode())
            process.stdin.close()
            for line in process.stdout:
                text = line.decode("utf-8", errors="replace")
                log.write(text)
                log.flush()
                print(text.encode("ascii", "replace").decode(), end="", flush=True)
            raise SystemExit(process.wait())
finally:
    subprocess.run(["docker", "volume", "rm", volume], check=False)
