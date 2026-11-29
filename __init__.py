# LICENSE
#
# This file is part of psysmon_matchfilter.
#
'''
Matched-Filter and SVD Subspace Detection package (``psysmon_matchfilter``) for pSysmon.

Overview
--------
``psysmon_matchfilter`` is a general-purpose seismic template-matching and Harris (2006)
SVD subspace detection toolbox designed for seamless pSysmon integration, with specialist
physical-amplitude, high-rate sub-second, and burst-episode analysis capabilities for
small-amplitude stick-slip bursts, volcanic drumbeats, and repeating earthquake swarms.

Package Module Map
------------------
- ``mf_utils.py``            : SCNL normalization, deduplicated channel matching,
                               gap-safe trace preparation, Strategy B boolean amplitude
                               masking, worker-count resolution, SQL pick loader,
                               JSON preset I/O, ResultBag publishing, and SQL EventCatalog export.
- ``mf_templates.py``        : Universal 5-format template bank ingestion (mf_builder,
                               psysmon_redpy stacks, aligned streams, direct read-only
                               REDPy HDF5, generic ObsPy streams) with physical ``ref_amp``
                               and non-1-bit ``phys_unit_norm_data`` preservation.
- ``mf_core.py``             : Multi-core time-tiled overlap-save FFT Matched-Filter
                               Detection (MFD) engine, exact in-place partition MAD
                               thresholding, Fourier sub-sample coherent amplitude
                               estimation, Strategy A gating, O(N log N) spatial-hash
                               deduplication, and vectorized episode/burst clustering.
- ``mf_subspace.py``         : Harris (2006) rank-k SVD Subspace Detection engine
                               (``per_channel`` and ``joint_network`` modes) with
                               time-tiled parallelism and BLAS k x k outage projection.
- ``mf_eqcorrscan.py``       : Lazy-imported live EQcorrscan (PR #615) benchmark adapter
                               with Strategy A/B parity and multi-core ``n_workers`` support.
- ``mf_template_builder.py`` : ``EventLooper`` child node for building moveout-aware
                               multi-channel templates from pSysmon SQL catalogs & picks.
- ``mf_detector.py``         : ``TimeWindowLooper`` child node for continuous MFD/Subspace
                               scanning, Strategy A/B limits, optional ``mf_burst_episodes.csv``,
                               headless diagnostic plots, ResultBag CSVs, and SQL export.
- ``mf_plots.py``            : Headless OO Matplotlib (``Figure`` + ``FigureCanvasAgg``)
                               diagnostic plotters (never imports ``matplotlib.pyplot``).
- ``plugins_mf_view.py``     : Interactive ``TraceDisplay`` ViewPlugin (``CTRL+M`` / ``ALT+M``)
                               with 3-artist ``vlines`` rendering, O(1) ``MeasurePoint`` (``M``),
                               and JSON preset export.

Isolation Guarantees
--------------------
- Collision-proof ``mf_*`` / ``plugins_mf_*`` filenames avoid shadowing pSysmon core modules.
- Zero top-level imports of ``eqcorrscan``, ``redpy``, or ``matplotlib.pyplot`` keep pSysmon
  startup fast and protect wxPython's ``WXAgg`` backend.
- Zero ``ActionItem`` widgets on ``CollectionNode``s guarantee 100% ``CollectionFileEncoder``
  JSON serialization compatibility.
'''

import locale

name = "Matched Filter Detection"
version = "0.2.0"
author = "Daniel Binder"
minPsysmonVersion = "0.0.1"
description = (
    "Multi-core time-tiled FFT Matched-Filter Detection (MFD), Harris (2006) SVD "
    "Subspace Detection, physical amplitude gating & transient masking, episode/burst "
    "clustering, moveout-aware template building, interactive TraceDisplay tuning, "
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


# Idempotent locale safeguard matching psysmon_redpy / psysmon_seismic:
# Prevents locale.Error raised by wxPython/Matplotlib on minimal Linux images
# that lack specific regional UTF-8 locale definitions.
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
