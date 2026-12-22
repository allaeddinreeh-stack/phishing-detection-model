import random
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# feature_name: [chance_of_appearing, weight]
features = {
    "ip_address": [6, 2],
    "long_url": [22, 1],
    "shortner": [9, 1.2],
    "at_symbol": [4, 2],
    "prefix_suffix": [20, 1.1],
    "many_subdomains": [25, 0.9],
    "no_https": [18, 1.3],
    "new_domain": [22, 1.3],
    "external_form": [8, 1.4],
    "redirect": [8, 0.8],
    "iframe": [5, 1],
    "sensitive_words": [15, 1]
}
names = ["ip_address", "long_url", "shortener", "at_symbol", "prefix_suffix", "many_subdomains",
           "no_https", "new_domain", "external_form", "redirect", "iframe", "sensitive_words"]

random.seed(42)

def generateData():
    rows = []
    for i in range(1000):
        row = []
        score = 0

        for name in features:
            chance, weight = features[name]
            choice = random.random()*100 # 0 to 100
            # if random choice is in the top 'chance' out of 100
            # so if chance is 6, if choice is 94 or more, then true
            if (choice >= 100-chance):
                row.append(1)
                score += weight
            else:
                row.append(0)

        score += random.uniform(-1.8, 1.8) # add extra noise

        # if score >= 2.9: website is phishing
        # else: website is legit
        if (score >= 2.9):
            row.append(1)
        else: 
            row.append(0)

        rows.append(row)
    return pd.DataFrame(rows, columns=names+["phishing"])

def test_model(name, model, X_train, X_test, y_train, y_test):
    model.fit(X_train, y_train)
    guesses = model.predict(X_test)
    matrix = confusion_matrix(y_test, guesses)
    tn, fp, fn, tp = matrix.ravel()
    # tn: legit sites guessed correctly
    # fp: legit sites guessed incorrectly (false positive)
    # fn: fake sites guessed incorrectly (false negative)
    # tp: fake sites guessed correctly

    accuracy = accuracy_score(y_test, guesses)
    precision = precision_score(y_test, guesses, zero_division=0)
    recall = recall_score(y_test, guesses, zero_division=0)
    f1 = f1_score(y_test, guesses, zero_division=0)

    # get percentage (fraction 0 to 1) 
    ##  of false positives and false negatives
    fp_rate = fp / (fp + tn)
    fn_rate = fn / (fn + tp)

    print_model(name, accuracy, precision, recall, f1, fp_rate, fn_rate, matrix)

    

def print_df(df):
    print("\nPhishing website detection")
    print("------------------------------")
    print("Dataset records:", len(df))
    print("Legitimate websites:", len(df[df["phishing"] == 0]))
    print("Phishing websites:", len(df[df["phishing"] == 1]))
    print("\n0 = Legitimate website, 1 = Phishing website\n")

def print_model(name, accuracy, precision, recall, f1, fp_rate, fn_rate, matrix):
    print(name)
    print("Accuracy:", round(accuracy, 3))
    print("Precision:", round(precision, 3))
    print("Recall:", round(recall, 3))
    print("F1-score:", round(f1, 3))
    print("False positive rate:", round(fp_rate, 3))
    print("False negative rate:", round(fn_rate, 3))
    print("Confusion matrix:")
    print(matrix)

def main():
    df = generateData()
    # index=False (dont write row names)
    df.to_csv("phishing_sample.csv", index=False)

    print_df(df)

    X = df.drop("phishing", axis=1) # features
    y = df["phishing"] # whether the site is legit or not

    # 80% to train the model; 20% to test the results
    # stratify=y allows both 80 and 20 sets to have a 
    ##           similar make up of fake and real sites 
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    decision_tree = DecisionTreeClassifier(max_depth=5, random_state=42)
    random_forest = RandomForestClassifier(n_estimators=100, random_state=42)

    test_model("Decision Tree", decision_tree, X_train, X_test, y_train, y_test)
    test_model("Random Forest", random_forest, X_train, X_test, y_train, y_test)

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Process Terminated (Ctrl+C)")
        exit(0)
    