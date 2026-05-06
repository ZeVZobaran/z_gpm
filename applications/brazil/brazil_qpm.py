# -*- coding: utf-8 -*-
"""
Created on Tue May  5 15:46:55 2026

runs a QPM for Brazil

@author: c337191
"""

from zgpm import BayesianGlobalQPM
import qpm_diagnostics as qd

est = BayesianGlobalQPM(data)
map_res = est.fit_map(maxiter=2000)

# Optional posterior sampling
idata = est.sample_pymc(
    start=map_res.x,
    draws=1000,
    tune=1000,
    chains=2,
    cores=1,
)