# LICENSE
#
# This file is part of psysmon_matchfilter.
#
'''
Matched-Filter and SVD Subspace Detection package for pSysmon.

Provides collection looper child nodes and a TraceDisplay visual tuning plugin for:
- Moveout-aware template building from pSysmon SQL catalogs and phase picks (EventLooper)
- Vectorized FFT overlap-save Matched-Filter Detection (MFD) with partial-outage
  and heterogeneous sampling-rate support (TimeWindowLooper)
- Harris (2006) rank-k SVD Subspace Detection (per-channel and joint-network modes)
- Interactive TraceDisplay score visualization, threshold tuning, MeasurePoint (M)
  readout, and JSON preset export (CTRL+M / ALT+M)
- Optional live EQcorrscan (PR #615) benchmark backend (lazy-imported only on demand)
'''

import locale

name = "Matched Filter Detection"
version = "0.1.0"
author = "Daniel Binder"
minPsysmonVersion = "0.0.1"
description = (
    "Vectorized FFT Matched-Filter Detection (MFD), Harris (2006) SVD Subspace "
    "Detection, moveout-aware template building, interactive TraceDisplay tuning, "
    "and optional EQcorrscan benchmarking."
)
website = "https://github.com/eqcorrscan/EQcorrscan"
docEntryPoint = "MatchFilter_psysmon_guide.md"

collection_node_modules = [
    'mf_template_builder',
    'mf_detector',
]

plugin_modules = [
    'plugins_mf_view',
]

processing_node_modules = []


# Idempotent locale safeguard matching psysmon_redpy / psysmon_seismic
if not getattr(locale.setlocale, '_psysmon_safe', False):
    _orig_setlocale = locale.setlocale

    def _safe_setlocale(category, loc=None):
        if loc is None:
            return _orig_setlocale(category)
        try:
            return _orig_setlocale(category, loc)
        except locale.Error:
            for fallback in ('C.utf8', 'en_US.utf8', '', 'C'):
                try:
                    return _orig_setlocale(category, fallback)
                except locale.Error:
                    continue
            return 'C'

    _safe_setlocale._psysmon_safe = True
    locale.setlocale = _safe_setlocale
