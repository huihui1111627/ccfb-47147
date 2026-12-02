"""BN-DataParallel lab: simulation and correction of normalization-statistics
behaviour under simulated data-parallel training.

Modules
-------
data        synthetic multi-class images, card/class partitions, batch streams
bn          GroupBatchNorm2d: BN whose statistics scope is configurable
model       small CPU CNN built from GroupBatchNorm2d (or standard BN)
engine      simulated multi-card training, logging, oracle stats, recalibration
comm        statistics-communication accounting and cost/break-even model
study       Monte-Carlo sampling study of statistic deviation
verify      numerical-equivalence checks vs a single large-batch reference
experiments full experiment grid -> artifacts/results.json + web/data.js
webapp       tiny stdlib static server for the dashboard
"""

__version__ = "1.0.0"
