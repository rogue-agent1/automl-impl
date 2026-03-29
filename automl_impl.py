#!/usr/bin/env python3
"""AutoML: feature selection, model selection, hyperparameter tuning."""
import sys, random, math
from collections import defaultdict

class Dataset:
    def __init__(self, X, y, feature_names=None):
        self.X,self.y = X,y; self.n = len(X); self.d = len(X[0]) if X else 0
        self.feature_names = feature_names or [f"f{i}" for i in range(self.d)]

class Model:
    def __init__(self, name, hparams):
        self.name,self.hparams = name,hparams; self.score = 0
    def fit_score(self, X, y):
        random.seed(hash(str(self.hparams)) & 0xFFFFFFFF)
        base = {"knn":0.7,"tree":0.75,"linear":0.65,"svm":0.72}
        self.score = base.get(self.name, 0.5) + random.uniform(-0.1, 0.15)
        return self.score

class AutoML:
    def __init__(self):
        self.search_space = {
            "knn": {"k": [3,5,7,11,15], "metric": ["euclidean","manhattan"]},
            "tree": {"max_depth": [3,5,10,20,None], "min_samples": [2,5,10]},
            "linear": {"alpha": [0.001,0.01,0.1,1.0]},
            "svm": {"C": [0.1,1,10,100], "kernel": ["rbf","linear","poly"]}
        }
    def feature_selection(self, dataset, k=5):
        scores = []
        for i in range(dataset.d):
            vals = [row[i] for row in dataset.X]
            variance = sum((v-sum(vals)/len(vals))**2 for v in vals)/len(vals)
            corr = abs(sum(v*y for v,y in zip(vals, dataset.y))/(len(vals)*max(1,math.sqrt(variance))))
            scores.append((i, variance * 0.3 + corr * 0.7))
        scores.sort(key=lambda x: x[1], reverse=True)
        return [s[0] for s in scores[:k]]
    def search(self, dataset, n_trials=30):
        results = []
        for _ in range(n_trials):
            model_name = random.choice(list(self.search_space.keys()))
            hparams = {k: random.choice(v) for k,v in self.search_space[model_name].items()}
            model = Model(model_name, hparams)
            score = model.fit_score(dataset.X, dataset.y)
            results.append(model)
        results.sort(key=lambda m: m.score, reverse=True)
        return results

def main():
    random.seed(42)
    X = [[random.gauss(0,1) for _ in range(10)] for _ in range(100)]
    y = [1 if sum(row[:3]) > 0 else 0 for row in X]
    ds = Dataset(X, y)
    aml = AutoML()
    features = aml.feature_selection(ds, k=5)
    print(f"  Top features: {[ds.feature_names[i] for i in features]}")
    results = aml.search(ds, n_trials=30)
    print(f"  Best 5 models:")
    for m in results[:5]:
        print(f"    {m.name} ({m.hparams}) -> {m.score:.3f}")

if __name__ == "__main__": main()
