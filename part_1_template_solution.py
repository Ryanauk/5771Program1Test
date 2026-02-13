# part_1_template_solution.py
# Note: only sklearn, numpy, utils and new_utils are allowed.

import numpy as np
import utils as u
import new_utils

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import KFold, ShuffleSplit, GridSearchCV, cross_validate
from sklearn.metrics import accuracy_score, precision_score, confusion_matrix


class Section1:
    def __init__(self, normalize=True, seed=None, frac_train=0.2):
        self.normalize = normalize
        self.seed = seed
        self.frac_train = frac_train

    # -------------------------
    # 1A
    # -------------------------
    def partA(self):
        return int(u.starter_code())

    # -------------------------
    # 1B
    # -------------------------
    def partB(self):
        X, y, Xtest, ytest = u.prepare_data()
        Xtrain, ytrain = u.filter_out_7_9s(X, y)
        Xtest, ytest = u.filter_out_7_9s(Xtest, ytest)

        # Scale to [0,1] (must modify data, not just check)
        Xtrain = new_utils.scale(Xtrain)
        Xtest = new_utils.scale(Xtest)

        # Labels must be ints
        ytrain = np.asarray(ytrain).astype(int)
        ytest = np.asarray(ytest).astype(int)

        # Required prints
        print("(Train) len(X), len(y):", len(Xtrain), len(ytrain))
        print("(Test)  len(X), len(y):", len(Xtest), len(ytest))
        print("Max Xtrain:", float(np.max(Xtrain)))
        print("Max Xtest:", float(np.max(Xtest)))

        answer = {}
        answer["number_of_samples"] = {
            "Xtrain": int(len(Xtrain)),
            "ytrain": int(len(ytrain)),
            "Xtest": int(len(Xtest)),
            "ytest": int(len(ytest)),
        }
        answer["data_bounds"] = {
            "min_Xtrain": float(np.min(Xtrain)),
            "max_Xtrain": float(np.max(Xtrain)),
            "min_Xtest": float(np.min(Xtest)),
            "max_Xtest": float(np.max(Xtest)),
        }
        return answer, Xtrain, ytrain, Xtest, ytest

    # helper: summarize cv output to float dict
    def _scores_dict(self, cv_out):
        acc = np.asarray(cv_out["test_score"])
        ft = np.asarray(cv_out["fit_time"])
        return {
            "mean_accuracy": float(acc.mean()),
            "std_accuracy": float(acc.std()),
            "mean_fit_time": float(ft.mean()),
            "std_fit_time": float(ft.std()),
        }

    # -------------------------
    # 1C
    # -------------------------
    def partC(self, X, y):
        clf = DecisionTreeClassifier(random_state=self.seed)
        cv = KFold(n_splits=5, shuffle=True, random_state=self.seed)

        cv_out = cross_validate(clf, X, y, cv=cv)
        scores = self._scores_dict(cv_out)

        print("DecisionTree (KFold) mean acc:", scores["mean_accuracy"])
        return {"clf": clf, "cv": cv, "scores": scores}

    # -------------------------
    # 1D
    # -------------------------
    def partD(self, X, y):
        clf = DecisionTreeClassifier(random_state=self.seed)
        cv = ShuffleSplit(n_splits=5, test_size=self.frac_train, random_state=self.seed)

        cv_out = cross_validate(clf, X, y, cv=cv)
        scores = self._scores_dict(cv_out)

        print("DecisionTree (ShuffleSplit) mean acc:", scores["mean_accuracy"])

        explain = (
            "KFold uses k disjoint folds so every sample is validated exactly once. "
            "ShuffleSplit makes repeated random train/validation splits; it is flexible "
            "but splits can overlap and some samples may appear multiple times (or not at all) in validation."
        )

        return {
            "clf": clf,
            "cv": cv,
            "scores": scores,
            "explain_kfold_vs_shuffle_split": explain,
        }

    # -------------------------
    # 1E
    # -------------------------
    def partE(self, X, y):
        out = {}
        for k in [2, 5, 8, 16]:
            clf = DecisionTreeClassifier(random_state=self.seed)
            cv = ShuffleSplit(n_splits=k, test_size=self.frac_train, random_state=self.seed)

            cv_out = cross_validate(clf, X, y, cv=cv)
            acc = np.asarray(cv_out["test_score"])
            scores = {"mean_accuracy": float(acc.mean()), "std_accuracy": float(acc.std())}

            # Required: print mean/std of accuracy ONLY (no training time)
            print(f"ShuffleSplit k={k}: mean_acc={scores['mean_accuracy']:.4f}, std_acc={scores['std_accuracy']:.4f}")

            out[k] = {"scores": scores}
        return out

    # -------------------------
    # 1F
    # -------------------------
    def partF(self, X, y):
        cv = ShuffleSplit(n_splits=5, test_size=self.frac_train, random_state=self.seed)

        clf_RF = RandomForestClassifier(random_state=self.seed)
        clf_DT = DecisionTreeClassifier(random_state=self.seed)

        rf_scores = self._scores_dict(cross_validate(clf_RF, X, y, cv=cv))
        dt_scores = self._scores_dict(cross_validate(clf_DT, X, y, cv=cv))

        model_highest_accuracy = "RandomForest" if rf_scores["mean_accuracy"] >= dt_scores["mean_accuracy"] else "DecisionTree"
        model_lowest_variance = "RandomForest" if rf_scores["std_accuracy"] <= dt_scores["std_accuracy"] else "DecisionTree"
        model_fastest = "RandomForest" if rf_scores["mean_fit_time"] <= dt_scores["mean_fit_time"] else "DecisionTree"

        return {
            "clf_RF": clf_RF,
            "cv_RF": cv,
            "scores_RF": rf_scores,
            "clf_DT": clf_DT,
            "cv_DT": cv,
            "scores_DT": dt_scores,
            "model_highest_accuracy": model_highest_accuracy,
            "model_lowest_variance": model_lowest_variance,
            "model_fastest": model_fastest,
        }

    # -------------------------
    # 1G
    # -------------------------
    def partG(self, X, y, Xtest, ytest):
        clf = RandomForestClassifier(random_state=self.seed)
        default_parameters = clf.get_params()

        cv = ShuffleSplit(n_splits=5, test_size=self.frac_train, random_state=self.seed)

        param_grid = {
            "criterion": ["gini", "entropy"],
            "max_depth": [None, 10, 20],
            "min_samples_split": [2, 5],
            "min_samples_leaf": [1, 2],
            "max_features": ["sqrt", "log2"],
        }

        grid_search = GridSearchCV(clf, param_grid=param_grid, cv=cv, scoring="accuracy", n_jobs=-1)
        grid_search.fit(X, y)

        best = grid_search.best_estimator_
        best.fit(X, y)

        yhat_train = best.predict(X)
        yhat_test = best.predict(Xtest)

        acc_train = float(accuracy_score(y, yhat_train))
        acc_test = float(accuracy_score(ytest, yhat_test))
        prec_train = float(precision_score(y, yhat_train, zero_division=0))
        prec_test = float(precision_score(ytest, yhat_test, zero_division=0))

        cm_train = confusion_matrix(y, yhat_train)
        cm_test = confusion_matrix(ytest, yhat_test)

        print("Train acc:", acc_train)
        print("Test acc:", acc_test)

        return {
            "clf": clf,
            "grid_search": grid_search,
            "default_parameters": default_parameters,
            "confusion_matrix": {"train": cm_train, "test": cm_test},
            "accuracy_full_training": {"train": acc_train, "test": acc_test},
            "precision_full_training": {"train": prec_train, "test": prec_test},
        }
