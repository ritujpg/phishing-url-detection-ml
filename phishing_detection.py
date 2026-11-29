import pandas as pd
import matplotlib.pyplot as plt
import math
import ipaddress

from urllib.parse import urlparse

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, plot_tree

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_auc_score
)


# ============================================================
# 1. LOAD DATASET
# ============================================================

print("\nLoading dataset...")

df = pd.read_csv("phishing_features.csv")

df = df.dropna(
    subset=["url", "label"]
).copy()

df = df.drop_duplicates(
    subset=["url"]
)

df["label"] = pd.to_numeric(
    df["label"],
    errors="coerce"
)

df = df.dropna(
    subset=["label"]
)

df["label"] = df["label"].astype(int)

# Keep only valid labels
df = df[
    df["label"].isin([0, 1])
].copy()


print("\nDataset loaded successfully!")

print(
    "Original dataset shape:",
    df.shape
)

print("\nOriginal label distribution:")

print(
    df["label"].value_counts()
)


# ============================================================
# 2. BALANCE DATASET
# ============================================================

print("\n==========================================")
print("BALANCING DATASET")
print("==========================================")


# Separate the two classes

legitimate = df[
    df["label"] == 0
].copy()

phishing = df[
    df["label"] == 1
].copy()


print(
    "\nLegitimate URLs:",
    len(legitimate)
)

print(
    "Phishing URLs:",
    len(phishing)
)


# Use the smaller class size
# so both classes have equal records

balanced_size = min(
    len(legitimate),
    len(phishing)
)


# Randomly select the same number
# from both classes

legitimate_balanced = legitimate.sample(
    n=balanced_size,
    random_state=42
)

phishing_balanced = phishing.sample(
    n=balanced_size,
    random_state=42
)


# Combine the two classes

df = pd.concat(
    [
        legitimate_balanced,
        phishing_balanced
    ],
    ignore_index=True
)


# Shuffle the balanced dataset

df = df.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)


print(
    "\nBalanced dataset shape:",
    df.shape
)

print("\nBalanced label distribution:")

print(
    df["label"].value_counts()
)


# ============================================================
# 3. FEATURE COLUMNS
# ============================================================

feature_columns = [

    "url_length",

    "num_dots",

    "has_https",

    "has_ip",

    "num_subdirs",

    "num_params",

    "suspicious_words",

    "tld",

    "special_char_count",

    "digits_count",

    "entropy"
]


categorical_features = [
    "tld"
]


numeric_features = [

    col
    for col in feature_columns
    if col not in categorical_features
]


# Handle missing TLD values

df["tld"] = (
    df["tld"]
    .fillna("")
    .astype(str)
)


# ============================================================
# 4. CHECK FEATURES AFTER BALANCING
# ============================================================

print("\n==========================================")
print("FEATURE ANALYSIS")
print("==========================================")


print(
    "\nAverage feature values by label:"
)

print(
    df.groupby("label")[
        numeric_features
    ]
    .mean()
    .round(3)
)


# ============================================================
# 5. CREATE X AND Y
# ============================================================

X = df[
    feature_columns
].copy()

y = df[
    "label"
].copy()


# ============================================================
# 6. TRAIN-TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(

    X,

    y,

    test_size=0.2,

    random_state=42,

    stratify=y
)


print("\n==========================================")
print("TRAIN-TEST SPLIT")
print("==========================================")


print(
    "Training records:",
    len(X_train)
)

print(
    "Testing records:",
    len(X_test)
)

print(
    "\nTraining label distribution:"
)

print(
    y_train.value_counts()
)

print(
    "\nTesting label distribution:"
)

print(
    y_test.value_counts()
)


# ============================================================
# 7. PREPROCESSING
# ============================================================

preprocessor = ColumnTransformer(

    transformers=[

        (
            "tld",

            OneHotEncoder(
                handle_unknown="ignore"
            ),

            categorical_features
        ),

        (
            "numeric",

            "passthrough",

            numeric_features
        )
    ]
)


# ============================================================
# 8. DECISION TREE
# ============================================================

model = Pipeline(

    steps=[

        (
            "preprocessor",

            preprocessor
        ),

        (
            "classifier",

            DecisionTreeClassifier(

                max_depth=5,

                random_state=42,

                # Dataset is already balanced
                class_weight=None
            )
        )
    ]
)


# ============================================================
# 9. TRAIN MODEL
# ============================================================

print("\n==========================================")
print("TRAINING DECISION TREE")
print("==========================================")


model.fit(
    X_train,
    y_train
)


print(
    "Decision Tree trained successfully!"
)


# ============================================================
# 10. PREDICTION
# ============================================================

y_pred = model.predict(
    X_test
)

y_prob = model.predict_proba(
    X_test
)[:, 1]


# ============================================================
# 11. MODEL EVALUATION
# ============================================================

accuracy = accuracy_score(
    y_test,
    y_pred
)


print("\n==========================================")
print("MODEL RESULTS")
print("==========================================")


print(
    f"Test Accuracy: "
    f"{accuracy * 100:.2f}%"
)


# Classification report

print(
    "\nClassification Report:"
)


print(
    classification_report(

        y_test,

        y_pred,

        labels=[0, 1],

        target_names=[
            "Legitimate",
            "Phishing"
        ],

        zero_division=0
    )
)


# ============================================================
# 12. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(

    y_test,

    y_pred,

    labels=[0, 1]
)


print(
    "\nConfusion Matrix:"
)

print(cm)


# ============================================================
# 13. ROC-AUC
# ============================================================

auc = roc_auc_score(

    y_test,

    y_prob
)


print(
    f"\nROC AUC: {auc:.4f}"
)


# ============================================================
# 14. SAVE CONFUSION MATRIX
# ============================================================

disp = ConfusionMatrixDisplay(

    confusion_matrix=cm,

    display_labels=[
        "Legitimate",
        "Phishing"
    ]
)


disp.plot(

    cmap="Blues",

    values_format="d"
)


plt.title(
    "Phishing URL Detection - Confusion Matrix"
)

plt.tight_layout()


plt.savefig(

    "confusion_matrix.png",

    dpi=300,

    bbox_inches="tight"
)


plt.close()


print(
    "\nConfusion matrix saved!"
)


# ============================================================
# 15. DECISION TREE
# ============================================================

trained_tree = (
    model.named_steps[
        "classifier"
    ]
)


feature_names = (

    model
    .named_steps[
        "preprocessor"
    ]
    .get_feature_names_out()
)


plt.figure(
    figsize=(28, 16)
)


plot_tree(

    trained_tree,

    feature_names=feature_names,

    class_names=[
        "Legitimate",
        "Phishing"
    ],

    filled=True,

    rounded=True,

    fontsize=10,

    precision=3
)


plt.title(

    "Phishing URL Detection - Decision Tree",

    fontsize=18
)


plt.tight_layout()


plt.savefig(

    "decision_tree.png",

    dpi=300,

    bbox_inches="tight"
)


plt.close()


print(
    "Decision tree saved!"
)


# ============================================================
# 16. FEATURE IMPORTANCE
# ============================================================

print("\n==========================================")
print("FEATURE IMPORTANCE")
print("==========================================")


importance = (
    trained_tree.feature_importances_
)


feature_importance = pd.DataFrame({

    "Feature":
        feature_names,

    "Importance":
        importance

})


feature_importance = (

    feature_importance

    .sort_values(

        by="Importance",

        ascending=False
    )
)


print(

    feature_importance.head(
        15
    ).to_string(
        index=False
    )
)


# ============================================================
# 17. URL FEATURE EXTRACTION
# ============================================================

def extract_url_features(url):

    url = url.strip()


    if not url:

        raise ValueError(
            "URL cannot be empty."
        )


    # Add scheme if missing

    if "://" not in url:

        url = (
            "http://"
            + url
        )


    parsed = urlparse(url)


    hostname = (
        parsed.hostname
        or ""
    )


    path = (
        parsed.path
        or ""
    )


    # --------------------------------------------------------
    # TLD
    # --------------------------------------------------------

    tld = (

        hostname.rsplit(
            ".",
            1
        )[-1].lower()

        if "." in hostname

        else ""
    )


    # --------------------------------------------------------
    # IP address
    # --------------------------------------------------------

    try:

        ipaddress.ip_address(
            hostname
        )

        has_ip = 1

    except ValueError:

        has_ip = 0


    # --------------------------------------------------------
    # Suspicious words
    # --------------------------------------------------------

    suspicious_list = [

        "login",

        "verify",

        "update",

        "secure",

        "account",

        "bank",

        "signin",

        "password"
    ]


    suspicious_count = sum(

        url.lower().count(word)

        for word
        in suspicious_list
    )


    # --------------------------------------------------------
    # Entropy
    # --------------------------------------------------------

    counts = {}


    for char in url:

        counts[char] = (

            counts.get(
                char,
                0
            ) + 1
        )


    entropy = 0.0


    for count in counts.values():

        p = (
            count
            / len(url)
        )

        entropy -= (

            p
            * math.log2(p)
        )


    # --------------------------------------------------------
    # Feature dictionary
    # --------------------------------------------------------

    features = {

        "url_length":
            len(url),

        "num_dots":
            url.count("."),

        "has_https":
            int(
                parsed.scheme.lower()
                == "https"
            ),

        "has_ip":
            has_ip,

        "num_subdirs":
            len([
                part

                for part
                in path.split("/")

                if part
            ]),

        "num_params":
            (
                len(
                    parsed.query.split(
                        "&"
                    )
                )

                if parsed.query

                else 0
            ),

        "suspicious_words":
            suspicious_count,

        "tld":
            tld,

        "special_char_count":
            sum(
                not char.isalnum()
                for char in url
            ),

        "digits_count":
            sum(
                char.isdigit()
                for char in url
            ),

        "entropy":
            entropy
    }


    return features


# ============================================================
# 18. TEST NEW URL
# ============================================================

print("\n==========================================")
print("PHISHING URL TESTER")
print("==========================================")


print(
    "Enter a URL to check."
)

print(
    "Type 'exit' to stop."
)


while True:

    user_url = input(
        "\nEnter URL: "
    ).strip()


    if user_url.lower() == "exit":

        print(
            "Testing ended."
        )

        break


    if not user_url:

        print(
            "Please enter a URL."
        )

        continue


    try:

        # Extract features

        features = (
            extract_url_features(
                user_url
            )
        )


        # Create DataFrame

        input_df = pd.DataFrame(

            [features],

            columns=feature_columns
        )


        # Predict

        prediction = (
            model.predict(
                input_df
            )[0]
        )


        # Probability

        probabilities = (

            model.predict_proba(
                input_df
            )[0]
        )


        # Actual class order

        classes = list(

            model
            .named_steps[
                "classifier"
            ]
            .classes_
        )


        phishing_index = (
            classes.index(1)
        )


        phishing_probability = (

            probabilities[
                phishing_index
            ] * 100
        )


        print(
            "\nURL:",
            user_url
        )


        if prediction == 1:

            print(
                "Prediction: PHISHING"
            )

        else:

            print(
                "Prediction: LEGITIMATE"
            )


        print(

            f"Model phishing probability: "
            f"{phishing_probability:.2f}%"
        )


    except Exception as e:

        print(
            "Error:",
            e
        )


print(
    "\nProgram completed successfully!"
)