import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

df = pd.read_csv("dataset/spam.csv", encoding="latin-1")

df = df[['v1', 'v2']]

df.columns = ['label', 'message']

df['label'] = df['label'].map({
    'ham': 0,
    'spam': 1
})

X = df['message']
y = df['label']

# Convert text into numbers
vectorizer = TfidfVectorizer()

X = vectorizer.fit_transform(X)

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print(X_train.shape)
print(X_test.shape)

from sklearn.naive_bayes import MultinomialNB

model = MultinomialNB()

model.fit(X_train, y_train)

print("Model Trained Successfully")

from sklearn.metrics import accuracy_score

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("Accuracy:", accuracy)

user_message = input("Enter Message: ")

message = [user_message]

message_vector = vectorizer.transform(message)

result = model.predict(message_vector)

if result[0] == 1:
    print("Spam")
else:
    print("Not Spam")