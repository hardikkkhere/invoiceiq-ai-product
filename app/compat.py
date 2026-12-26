import warnings
import joblib
import sklearn.compose._column_transformer as _ct

# Compatibility shim for pipelines pickled in scikit-learn <= 1.6 and loaded in >= 1.7
if not hasattr(_ct, "_RemainderColsList"):
    class _RemainderColsList(list):
        pass
    _ct._RemainderColsList = _RemainderColsList


def _patch_estimator(obj, visited=None):
    """Recursively patch renamed private attributes from sklearn 1.6.x for sklearn 1.7-1.10+."""
    if visited is None:
        visited = set()
    obj_id = id(obj)
    if obj_id in visited:
        return
    visited.add(obj_id)

    if type(obj).__name__ == "SimpleImputer" and not hasattr(obj, "_fill_dtype"):
        if hasattr(obj, "_fit_dtype"):
            obj._fill_dtype = obj._fit_dtype

    if isinstance(obj, (list, tuple, set)):
        for item in obj:
            _patch_estimator(item, visited)
    elif isinstance(obj, dict):
        for val in obj.values():
            _patch_estimator(val, visited)
    elif hasattr(obj, "__dict__") and type(obj).__module__.startswith("sklearn"):
        for val in vars(obj).values():
            _patch_estimator(val, visited)


def safe_load_joblib(path):
    """Load a joblib model with sklearn version compatibility patches."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = joblib.load(path)
    _patch_estimator(model)
    return model
