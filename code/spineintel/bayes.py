"""PyMC helpers. Import this BEFORE pymc so the PyTensor workaround applies."""
import os
os.environ.setdefault("PYTENSOR_FLAGS", "optimizer_excluding=local_subtensor_merge_slice")  # PyTensor 3.x int8 slice-merge bug

THRESHOLDS = {"max_rhat": 1.01, "min_ess_bulk": 400, "divergences": 0}

def diagnostics(idata, var_names=None):
    import arviz as az
    s = az.summary(idata, var_names=var_names)
    d = {"max_rhat": float(s.r_hat.max()), "min_ess_bulk": float(s.ess_bulk.min()),
         "divergences": int(idata.sample_stats.diverging.values.sum())}
    d["pass"] = d["max_rhat"] <= THRESHOLDS["max_rhat"] and d["min_ess_bulk"] >= THRESHOLDS["min_ess_bulk"] and d["divergences"] == 0
    return d

def save(idata, path):
    """Save a posterior; needs h5netcdf or netCDF4 in the env (conda install -c conda-forge h5netcdf)."""
    try:
        idata.to_netcdf(path, engine="h5netcdf")
    except Exception as e:
        raise RuntimeError(f"saving posteriors needs h5netcdf: {e}")

def as_model_array(df_or_array, dtype=float):
    """PyTensor 3 compiled kernels mis-handle column-major (Fortran-order) arrays, which pandas .values can return after
    merges ("Vectorized input has an incompatible shape"). Always pass data to pm.Data through this."""
    import numpy as np
    a = df_or_array.values if hasattr(df_or_array, "values") else df_or_array
    return np.ascontiguousarray(a, dtype=dtype)
