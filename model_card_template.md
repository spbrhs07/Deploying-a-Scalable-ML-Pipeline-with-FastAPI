# Model Card

For additional information see the Model Card paper: https://arxiv.org/pdf/1810.03993.pdf

## Model Details
A random forest classifier (scikit-learn 1.5.1, RandomForestClassifier with default hyperparameters) that predicts whether a person’s annual income is above $50K. Categorical features are one-hot encoded and numeric features are used as they are.

## Intended Use
For learning and demonstrating how to train, test and deploy a model behind a FastAPI service. It is not intended for decisions about real people, such as hiring, lending, housing or benefits.

## Training Data
Census income data (data/census.csv) with 32,561 rows, 14 features and the salary label. About 24% of rows are labeled >50K. Leading spaces after delimiters are skipped on load. An 80% split, stratified by salary with random_state=42, is used for training. Missing values appear as ? and are treated as their own category.

## Evaluation Data
The remaining 20% (6,513 rows), processed with the encoder and label binarizer fitted on the training data.

## Metrics
Precision: 0.7353
Recall: 0.6378
F1: 0.6831

## Ethical Considerations
The model uses sensitive attributes, including race, sex and native country, and can reproduce historical income inequalities present in the data. Recall is lower for women than for men, and lower for Black and Amer-Indian-Eskimo people than for White people, so higher earners in these groups are missed more often. No bias mitigation has been applied.

## Caveats and Recommendations
The data is unbalanced: about 67% male, 85% White and 90% from the United States. Metrics for small slices are unreliable. The data is historical and should not be taken to reflect current incomes. Before any wider use, consider a fairness audit, removing or testing the effect of sensitive features, hyperparameter tuning and cross-validation.