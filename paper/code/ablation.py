"""Repeated synthetic source samples for the two certified prior estimators."""
import math
import random
import statistics
from controls import OUT, write_csv

def main():
    rows = []
    for g, p in enumerate((0.01,0.5), 1):
        truth = p * (1-p)
        for n in (32,256,4096,16384):
            by_method = {1:[], 2:[]}
            for trial in range(100):
                rng = random.Random(100003*trial + 97*n + g)
                a = [int(rng.random()<p) for _ in range(n)]
                freq = sum(a)/n
                paired = sum(a[i]!=a[i+1] for i in range(0,n,2))/n
                u = freq*(1-freq)*n/(n-1)
                for method, est, margin in [(1,paired,math.sqrt(math.log(6/.05)/(4*n))),
                                             (2,u,math.sqrt(math.log(6/.05)/(2*n)))]:
                    lower = max(0, est-margin)
                    by_method[method].append((est,lower))
            for method, samples in by_method.items():
                lowers = [r[1] for r in samples]
                rows.append([g,n,method,truth,statistics.mean(r[0] for r in samples),
                             statistics.mean(lowers),statistics.stdev(lowers),
                             sum(v<=truth+1e-14 for v in lowers)/len(lowers)])
    write_csv(OUT/"ablation.csv",
              "group n method truth estimate lower sd coverage".split(),rows)

if __name__ == "__main__":
    main()
