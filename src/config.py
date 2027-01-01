"""Choices made with cross-validation on the training set (see ``src.compare``)."""

# One of the keys of DEBT_OPTIONS in src/cleaning.py. The options score almost the
# same; "amount" was chosen because it matches what the column really holds.
DEBT_OPTION = "amount"

# Names of models trained with class weights. Empty: all three are unweighted,
# because weights inflate the probabilities this project is about.
WEIGHTED_MODELS = ()

# Settings of the original notebook, kept only for the old-versus-new comparison
OLD_DEBT_OPTION = "cap"
OLD_WEIGHTED_MODELS = ("Random Forest", "XGBoost")
