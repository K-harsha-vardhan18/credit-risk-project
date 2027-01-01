"""Choices made with cross-validation on the training set (see ``src.compare``)."""

# One of the keys of DEBT_OPTIONS in src/cleaning.py. None means not chosen yet.
DEBT_OPTION = None

# Names of models trained with class weights. Empty: all three are unweighted,
# because weights inflate the probabilities this project is about.
WEIGHTED_MODELS = ()
