import numpy as np
import shap


def shap_values(model, features):
    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(features)
    return np.asarray(values)
