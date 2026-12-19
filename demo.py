from data import prepare
from pipeline import run_eval, publish

if __name__ == "__main__":
    prepare()
    for name in ["baseline", "forest", "dummy"]:
        run_eval(name, local=True)
    publish("baseline", local=True)
    publish("forest", local=True)
    print("Release ready. Run python checks.py")
