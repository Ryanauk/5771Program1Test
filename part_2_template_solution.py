# part_2_template_solution.py
# Note: only sklearn, numpy, utils and new_utils are allowed.

import numpy as np
import utils as u
import new_utils

from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import KFold, ShuffleSplit, GridSearchCV, cross_validate
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, confusion_matrix


class Section2:
    def __init__(self, normalize=True, seed=None, frac_train=0.2):
        self.normalize = normalize
        self.seed = seed
        self.frac_train = frac_train

    # ---------------------------------------------------------
    # 2A
    # ---------------------------------------------------------
    def partA(self):
        # Load full MNIST (no filtering)
        X, y, Xtest, ytest = u.prepare_data()

        # Scale X matrices to [0,1]
        Xtrain = new_utils.scale(X)
        Xtest = new_utils.scale(Xtest)

        # Int labels
        ytrain = np.asarray(y).astype(int)
        ytest = np.asarray(ytest).astype(int)

        # Print class distributions + number of classes
        uniq_tr, counts_tr = np.unique(ytrain, return_counts=True)
        uniq_te, counts_te = np.unique(ytest, return_counts=True)
        print("Train class counts:", {int(k): int(v) for k, v in zip(uniq_tr, counts_tr)})
        print("Test class counts:", {int(k): int(v) for k, v in zip(uniq_te, counts_te)})
        print("Num classes train:", int(len(uniq_tr)))
        print("Num classes test:", int(len(uniq_te)))

        answer = {}
        answer["nb_classes"] = {"train": int(len(uniq_tr)), "test": int(len(uniq_te))}
        # counts as numpy arrays (autograder expects ndarray)
        answer["class_count"] = {"train": new_utils.class_counts(ytrain, 10), "test": new_utils.class_counts(ytest, 10)}
        answer["nb_samples_data"] = {"Xtrain": int(len(Xtrain)), "ytrain": int(len(ytrain)), "Xtest": int(len(Xtest)), "ytest": int(len(ytest))}
        answer["max_data"] = {"max_Xtrain": float(np.max(Xtrain)), "max_Xtest": float(np.max(Xtest))}

        return answer, Xtrain, ytrain, Xtest, ytest

    # helper summaries
    def _scores_dict(self, cv_out):
        acc = np.asarray(cv_out["test_score"])
        ft = np.asarray(cv_out["fit_time"])
        return {
            "mean_accuracy": float(acc.mean()),
            "std_accuracy": float(acc.std()),
            "mean_fit_time": float(ft.mean()),
            "std_fit_time": float(ft.std()),
        }

    # ---------------------------------------------------------
    # 2B
    # ---------------------------------------------------------
    def partB(self, X, y, Xtest, ytest, ntrain_list=None, ntest_list=None):
        if ntrain_list is None:
            ntrain_list = []
        if ntest_list is None:
            ntest_list = []

        answer = {}

        for ntrain, ntest in zip(ntrain_list, ntest_list):
            # sub-sample as specified
            Xtr = X[0:ntrain, :]
            ytr = y[0:ntrain]
            Xte = X[ntrain:ntrain + ntest, :]
            yte = y[ntrain:ntrain + ntest]

            # class counts lists (required)
            class_count_train = new_utils.class_counts(ytr, 10).tolist()
            class_count_test = new_utils.class_counts(yte, 10).tolist()

            # 1C-like: DecisionTree + KFold
            clf_1c = DecisionTreeClassifier(random_state=self.seed)
            cv_1c = KFold(n_splits=5, shuffle=True, random_state=self.seed)
            scores_1c = self._scores_dict(cross_validate(clf_1c, Xtr, ytr, cv=cv_1c))

            # 1D-like: DecisionTree + ShuffleSplit
            clf_1d = DecisionTreeClassifier(random_state=self.seed)
            cv_1d = ShuffleSplit(n_splits=5, test_size=self.frac_train, random_state=self.seed)
            scores_1d = self._scores_dict(cross_validate(clf_1d, Xtr, ytr, cv=cv_1d))

            # 1F-like: LogisticRegression (300 iters) + ShuffleSplit
            cv_1f = ShuffleSplit(n_splits=5, test_size=self.frac_train, random_state=self.seed)
            clf_1f = LogisticRegression(max_iter=300, random_state=self.seed, n_jobs=None)
            cv_out_1f = cross_validate(clf_1f, Xtr, ytr, cv=cv_1f)
            mean_cv_accuracy_1f = float(np.mean(cv_out_1f["test_score"]))

            # Fit once to report train/test accuracy
            clf_1f.fit(Xtr, ytr)
            pred_tr = clf_1f.predict(Xtr)
            pred_te = clf_1f.predict(Xte)
            accuracy_train_1f = float(accuracy_score(ytr, pred_tr))
            accuracy_test_1f = float(accuracy_score(yte, pred_te))
            confusion_matrix_1f = {"train": confusion_matrix(ytr, pred_tr), "test": confusion_matrix(yte, pred_te)}

            explain_multiclass = (
                "Multi-class logistic regression can be implemented as one-vs-rest (OvR) or as a single "
                "multinomial (softmax) model. In OvR, the algorithm trains one binary classifier per class. "
                "In multinomial logistic regression, the model learns one weight vector per class and uses a "
                "softmax normalization to produce class probabilities across all classes."
            )

            # 1G-like: Grid search for LogisticRegression hyperparameters (C)
            clf_1g = LogisticRegression(max_iter=300, random_state=self.seed, n_jobs=None)
            default_parameters_1g = clf_1g.get_params()

            param_grid = {"C": [0.1, 1.0, 10.0]}
            grid_search_1g = GridSearchCV(clf_1g, param_grid=param_grid, cv=cv_1d, scoring="accuracy", n_jobs=-1)
            grid_search_1g.fit(Xtr, ytr)
            best_estimator_1g = grid_search_1g.best_estimator_

            best_estimator_1g.fit(Xtr, ytr)
            pred_tr_g = best_estimator_1g.predict(Xtr)
            pred_te_g = best_estimator_1g.predict(Xte)

            cm_train_g = confusion_matrix(ytr, pred_tr_g)
            cm_test_g = confusion_matrix(yte, pred_te_g)

            acc_train_g = float(accuracy_score(ytr, pred_tr_g))
            acc_test_g = float(accuracy_score(yte, pred_te_g))
            prec_test_g = float(precision_score(yte, pred_te_g, average="macro", zero_division=0))

            # hard-to-distinguish pairs: largest off-diagonal confusions on test
            cm = cm_test_g.copy()
            np.fill_diagonal(cm, 0)
            # get top 3 pairs
            flat_idx = np.argsort(cm.ravel())[::-1]
            pairs = []
            for idx in flat_idx:
                if cm.ravel()[idx] == 0:
                    break
                i = int(idx // cm.shape[1])
                j = int(idx % cm.shape[1])
                pairs.append((i, j))
                if len(pairs) >= 3:
                    break
            hard_pairs = set(pairs)

            answer[int(ntrain)] = {
                "ntrain": int(ntrain),
                "ntest": int(ntest),
                "class_count_train": class_count_train,
                "class_count_test": class_count_test,

                "clf_1c": clf_1c,
                "cv_1c": cv_1c,
                "scores_1c": scores_1c,

                "clf_1d": clf_1d,
                "cv_1d": cv_1d,
                "scores_1d": scores_1d,

                "clf_1f": clf_1f,
                "cv_1f": cv_1f,
                "accuracy_train_1f": accuracy_train_1f,
                "accuracy_test_1f": accuracy_test_1f,
                "mean_cv_accuracy_1f": mean_cv_accuracy_1f,
                "confusion_matrix_1f": confusion_matrix_1f,
                "explain_multiclass_logistic_regression": explain_multiclass,

                "clf_1g": clf_1g,
                "best_estimator_1g": best_estimator_1g,
                "grid_search_1g": grid_search_1g,
                "default_parameters_1g": default_parameters_1g,
                "confusion_matrix_1g": {"train": cm_train_g, "test": cm_test_g},
                "accuracy_1g": {"train": acc_train_g, "test": acc_test_g},
                "precision_1g": {"test_macro": prec_test_g},
                "class_count_1g": {"train": class_count_train, "test": class_count_test},
                "hard_to_distinguish_pairs": hard_pairs,
            }

            # prints requested (keep brief)
            print(f"ntrain={ntrain}, ntest={ntest}, train_acc={accuracy_train_1f:.4f}, test_acc={accuracy_test_1f:.4f}")

        return answer
