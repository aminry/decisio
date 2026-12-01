import json
import sys

a = json.load(open(sys.argv[1]))
b = json.load(open(sys.argv[2]))
same = n = 0
dps = []
for x, y in zip(a, b):
    for k in x:
        n += 1
        t = x[k]["type"]
        if t == "choice":
            same += x[k]["choice"] == y[k]["choice"]
            dps.append(max(abs(x[k]["probabilities"][o] - y[k]["probabilities"][o]) for o in x[k]["probabilities"]))
        elif t == "noul":
            same += (x[k]["noul"] > 0.5) == (y[k]["noul"] > 0.5)
            dps.append(abs(x[k]["noul"] - y[k]["noul"]))
        else:
            same += round(x[k]["score"]) == round(y[k]["score"])
            dps.append(max(abs(x[k]["probabilities"][o] - y[k]["probabilities"][o]) for o in x[k]["probabilities"]))
print(
    json.dumps(
        {"answers": n, "same_top": same, "share": round(same / n, 4), "mean_max_dp": round(sum(dps) / len(dps), 4)}
    )
)
