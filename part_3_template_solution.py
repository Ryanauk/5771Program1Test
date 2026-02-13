# part_3_template_solution.py
# Note: only sklearn, numpy, utils and new_utils are allowed.

import numpy as np
import utils as u
import new_utils

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.metrics import top_k_accuracy_score, accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import make_scorer


class Section3:
    def __init__(self, normalize=True, frac_train=0.2, seed=42):
        self.seed = seed
        self.normalize = normalize
        self.frac_train = frac_train

    # --------------------------------------------------------------------------
    # 3A
    # --------------------------------------------------------------------------
    def partA(self, Xtrain, ytrain, Xtest, ytest):
        # Use same classifier family as end of Section2: LogisticRegression with 300 iters.
        # (We keep it simple and consistent.)
        Xtrain = new_utils.scale(Xtrain)
        Xtest = new_utils.scale(Xtest)
        ytrain = np.asarray(ytrain).astype(int)
        ytest = np.asarray(ytest).astype(int)

        clf = LogisticRegression(max_iter=300, random_state=self.seed, n_jobs=None)
        clf.fit(Xtrain, ytrain)

        # predict probabilities for top-k accuracy
        proba_train = clf.predict_proba(Xtrain)
        proba_test = clf.predict_proba(Xtest)

        answer = {}
        topk = {}
        plot_train = []
        plot_test = []

        labels = np.arange(10)

        for k in [1, 2, 3, 4, 5]:
            s_tr = float(top_k_accuracy_score(ytrain, proba_train, k=k, labels=labels))
            s_te = float(top_k_accuracy_score(ytest, proba_test, k=k, labels=labels))
            answer[k] = {"score_train": s_tr, "score_test": s_te}
            topk[k] = [s_tr, s_te]
            plot_train.append((k, s_tr))
            plot_test.append((k, s_te))

        answer["top_k_accuracy"] = topk
        answer["clf"] = clf
        answer["plot_k_vs_score_train"] = plot_train
        answer["plot_k_vs_score_test"] = plot_test
        answer["text_rate_accuracy_change"] = (
            "Top-k accuracy increases as k grows because the true label has more chances to appear "
            "in the top-k predictions. The gains typically diminish as k becomes larger."
        )
        answer["text_is_topk_useful_and_why"] = (
            "For MNIST, top-k can be useful to measure whether the model is 'almost correct' "
            "when it misses the top-1 label, but top-1 accuracy is usually the primary metric."
        )

        return answer, Xtrain, ytrain, Xtest, ytest

    # --------------------------------------------------------------------------
    # 3B
    # --------------------------------------------------------------------------
    def partB(self, X, y, Xtest, ytest):
        # Build binary, imbalanced dataset: keep all 7s, drop 90% of 9s.
        X = new_utils.scale(X)
        Xtest = new_utils.scale(Xtest)
        y = np.asarray(y).astype(int)
        ytest = np.asarray(ytest).astype(int)

        # Filter 7/9 using utils for consistency
        X_bin, y_bin = u.filter_out_7_9s(X, y)
        Xtest_bin, ytest_bin = u.filter_out_7_9s(Xtest, ytest)

        # Convert 7->0, 9->1
        y_bin = np.where(np.asarray(y_bin).astype(int) == 7, 0, 1).astype(int)
        ytest_bin = np.where(np.asarray(ytest_bin).astype(int) == 7, 0, 1).astype(int)

        # Remove 90% of class 1 (the 9s) from training set only
        idx_ones = np.where(y_bin == 1)[0]
        idx_zeros = np.where(y_bin == 0)[0]

        rng = np.random.RandomState(self.seed)
        keep_ones = rng.choice(idx_ones, size=max(1, int(0.1 * len(idx_ones))), replace=False)

        keep_idx = np.concatenate([idx_zeros, keep_ones])
        keep_idx.sort()

        X_imb = X_bin[keep_idx]
        y_imb = y_bin[keep_idx]

        # Required prints
        print("Imbalanced train size:", int(len(y_imb)))
        uniq, cnt = np.unique(y_imb, return_counts=True)
        for u0, c0 in zip(uniq, cnt):
            print(f"Class {int(u0)} count: {int(c0)}")

        answer = {}
        answer["number_of_samples"] = {
            "Xtrain": int(len(X_imb)),
            "ytrain": int(len(y_imb)),
            "Xtest": int(len(Xtest_bin)),
            "ytest": int(len(ytest_bin)),
        }
        answer["data_bounds"] = {
            "min_Xtrain": float(np.min(X_imb)),
            "max_Xtrain": float(np.max(X_imb)),
            "min_Xtest": float(np.min(Xtest_bin)),
            "max_Xtest": float(np.max(Xtest_bin)),
        }
        answer["class_counts"] = {
            "train_0": int(np.sum(y_imb == 0)),
            "train_1": int(np.sum(y_imb == 1)),
            "test_0": int(np.sum(ytest_bin == 0)),
            "test_1": int(np.sum(ytest_bin == 1)),
        }

        return answer, X_imb, y_imb, Xtest_bin, ytest_bin

    # helper: metrics dict from cross_validate
    def _mean_std_metrics(self, cv_out):
        def ms(key):
            arr = np.asarray(cv_out[key])
            return float(arr.mean()), float(arr.std())
        m_acc, s_acc = ms("test_accuracy")
        m_prec, s_prec = ms("test_precision")
        m_rec, s_rec = ms("test_recall")
        m_f1, s_f1 = ms("test_f1")
        mean_metrics = {"accuracy": m_acc, "precision": m_prec, "recall": m_rec, "f1": m_f1}
        std_metrics = {"accuracy": s_acc, "precision": s_prec, "recall": s_rec, "f1": s_f1}
        return mean_metrics, std_metrics

    # --------------------------------------------------------------------------
    # 3C
    # --------------------------------------------------------------------------
    def partC(self, X, y, Xtest, ytest):
        X = new_utils.scale(X)
        Xtest = new_utils.scale(Xtest)
        y = np.asarray(y).astype(int)
        ytest = np.asarray(ytest).astype(int)

        clf = SVC(kernel="rbf", C=1.0, gamma="scale", random_state=self.seed)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.seed)

        scoring = {
            "accuracy": "accuracy",
            "precision": make_scorer(precision_score, zero_division=0),
            "recall": make_scorer(recall_score, zero_division=0),
            "f1": make_scorer(f1_score, zero_division=0),
        }

        cv_out = cross_validate(clf, X, y, cv=cv, scoring=scoring)
        mean_metrics, std_metrics = self._mean_std_metrics(cv_out)

        print("test_accuracy mean=", mean_metrics["accuracy"], "std=", std_metrics["accuracy"])
        print("test_precision mean=", mean_metrics["precision"], "std=", std_metrics["precision"])
        print("test_recall mean=", mean_metrics["recall"], "std=", std_metrics["recall"])
        print("test_f1 mean=", mean_metrics["f1"], "std=", std_metrics["f1"])

        # Fit on full training to compute confusion matrices
        clf.fit(X, y)
        pred_tr = clf.predict(X)
        pred_te = clf.predict(Xtest)

        cm_train = confusion_matrix(y, pred_tr)
        cm_test = confusion_matrix(ytest, pred_te)

        is_prec_higher = bool(mean_metrics["precision"] > mean_metrics["recall"])
        explain = (
            "With class imbalance, the classifier often predicts the majority class more confidently. "
            "This can yield high precision (few false positives) but lower recall (more false negatives) "
            "for the minority class. The observed relationship depends on the decision boundary."
        )

        return {
            "scores": {
                "mean_accuracy": mean_metrics["accuracy"],
                "mean_precision": mean_metrics["precision"],
                "mean_recall": mean_metrics["recall"],
                "mean_f1": mean_metrics["f1"],
                "std_accuracy": std_metrics["accuracy"],
                "std_precision": std_metrics["precision"],
                "std_recall": std_metrics["recall"],
                "std_f1": std_metrics["f1"],
            },
            "mean_metrics": mean_metrics,
            "std_metrics": std_metrics,
            "cv": cv,
            "clf": clf,
            "is_precision_higher_than_recall": is_prec_higher,
            "explain_is_precision_higher_than_recall": explain,
            "confusion_matrix_train": cm_train,
            "confusion_matrix_test": cm_test,
            "confusion_matrix": cm_test,
        }

    # --------------------------------------------------------------------------
    # 3D
    # --------------------------------------------------------------------------
    def partD(self, X, y, Xtest, ytest):
        X = new_utils.scale(X)
        Xtest = new_utils.scale(Xtest)
        y = np.asarray(y).astype(int)
        ytest = np.asarray(ytest).astype(int)

        classes = np.unique(y)
        weights_arr = compute_class_weight(class_weight="balanced", classes=classes, y=y)
        class_weights = {int(c): float(w) for c, w in zip(classes, weights_arr)}
        print("Computed class weights:", class_weights)

        clf = SVC(kernel="rbf", C=1.0, gamma="scale", class_weight=class_weights, random_state=self.seed)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.seed)

        scoring = {
            "accuracy": "accuracy",
            "precision": make_scorer(precision_score, zero_division=0),
            "recall": make_scorer(recall_score, zero_division=0),
            "f1": make_scorer(f1_score, zero_division=0),
        }

        cv_out = cross_validate(clf, X, y, cv=cv, scoring=scoring)
        mean_metrics, std_metrics = self._mean_std_metrics(cv_out)

        print("WEIGHTED test_accuracy mean=", mean_metrics["accuracy"], "std=", std_metrics["accuracy"])
        print("WEIGHTED test_precision mean=", mean_metrics["precision"], "std=", std_metrics["precision"])
        print("WEIGHTED test_recall mean=", mean_metrics["recall"], "std=", std_metrics["recall"])
        print("WEIGHTED test_f1 mean=", mean_metrics["f1"], "std=", std_metrics["f1"])

        clf.fit(X, y)
        pred_tr = clf.predict(X)
        pred_te = clf.predict(Xtest)

        cm_train = confusion_matrix(y, pred_tr)
        cm_test = confusion_matrix(ytest, pred_te)

        return {
            "scores": {
                "mean_accuracy": mean_metrics["accuracy"],
                "mean_precision": mean_metrics["precision"],
                "mean_recall": mean_metrics["recall"],
                "mean_f1": mean_metrics["f1"],
                "std_accuracy": std_metrics["accuracy"],
                "std_precision": std_metrics["precision"],
                "std_recall": std_metrics["recall"],
                "std_f1": std_metrics["f1"],
            },
            "mean_metrics": mean_metrics,
            "std_metrics": std_metrics,
            "cv": cv,
            "clf": clf,
            "class_weights": class_weights,
            "confusion_matrix_train": cm_train,
            "confusion_matrix_test": cm_test,
            "confusion_matrix": cm_test,
            "weight_dict": class_weights,
            "explain_purpose_of_class_weights": (
                "Class weights increase the penalty for misclassifying minority-class examples, "
                "encouraging the model to pay more attention to them."
            ),
            "explain_performance_difference": (
                "With class weights, recall for the minority class often increases (fewer false negatives), "
                "while precision may decrease (more false positives)."
            ),
        }
