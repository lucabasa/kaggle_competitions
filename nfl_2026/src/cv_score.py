from tubesml import CrossValidate

class GroupCrossValidate(CrossValidate):
    def __init__(self, data,
            target,
            estimator,
            cv,
            test=None,
            target_proc=None,
            imp_coef=False,
            pdp=None,
            shap=False,
            class_pos=1,
            shap_sample=700,
            predict_proba=False,
            early_stopping=False,
            fit_params=None,
            regression=True,
            multiclass=False,
            check_shap_additivity=True,
            groups=None,
            pseudo_label=False,
            pseudo_label_confidence=0.95,):
        self.train = data.copy()
        if test is None:
            self.df_test = None
        else:
            self.df_test = test.copy()
        self.target = target.copy()
        self.estimator = estimator
        self.cv = cv
        self.target_proc = target_proc
        self.imp_coef = imp_coef
        self.pdp = pdp
        self.shap = shap
        self.class_pos = class_pos
        self.shap_sample = shap_sample
        self.predict_proba = predict_proba
        self.early_stopping = early_stopping
        self.fit_params = fit_params
        self.regression = regression
        self.multiclass = multiclass
        self.check_shap_additivity = check_shap_additivity
        if groups is None:
            self.groups = None
        else:
            self.groups = data[groups]
            self.train = data.drop(groups, axis=1).copy()
        self.pseudo_label = pseudo_label
        self.pseudo_label_confidence = pseudo_label_confidence
        self._check_input()
        self._initialize_loop()
