import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import re
import nltk
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from wordcloud import WordCloud
from nltk.stem import WordNetLemmatizer

# --------------------------------------------------------
os.makedirs("visuals", exist_ok=True)
os.makedirs("results", exist_ok=True)
# --------------------------------------------------------

def load_data(fake_path='Fake.csv', true_path='True.csv'):
    df_fake = pd.read_csv(fake_path, encoding='latin1')
    df_fake['label'] = 0
    df_true = pd.read_csv(true_path, encoding='latin1')
    df_true['label'] = 1
    data = pd.concat([df_fake, df_true], axis=0)
    print("\n Data loaded successfully!")
    print("Shape:", data.shape)
    print(data.head(3))
    return data


def Clean_text_advanced(text):
    lemmatizer = WordNetLemmatizer()
    text = re.sub(r'[^A-Za-z\s]', '', text.lower())
    words = text.split()
    words = [lemmatizer.lemmatize(w) for w in words if w not in stopwords.words('english')]
    return ' '.join(words)


def Explore_data(data):
    print("\nBasic Info ")
    print(data.info())
    print("\n Missing Values ")
    print(data.isnull().sum())
    print("\nLabel Count ---")
    print(data['label'].value_counts())

    data['text_len'] = data['text'].apply(len)
    plt.figure(figsize=(7,4))
    sns.histplot(data['text_len'], bins=50, kde=True, color='skyblue')
    plt.title("Matn uzunliklari taqsimoti")
    plt.savefig("visuals/text_length_distribution.png", dpi=300, bbox_inches='tight')
    plt.close()

    plt.figure(figsize=(6,4))
    sns.countplot(x='label', data=data)
    plt.title("Fake vs Real yangiliklar soni")
    plt.savefig("visuals/fake_vs_real_count.png", dpi=300, bbox_inches='tight')
    plt.close()


def compare_models(X_train, X_test, y_train, y_test):
    models = {
        "LogisticRegression": LogisticRegression(max_iter=1000),
        "NaiveBayes": MultinomialNB(),
        "SVM": LinearSVC(),
        "RandomForest": RandomForestClassifier(n_estimators=200)
    }
    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        acc = accuracy_score(y_test, pred)
        results[name] = acc
        print(f"{name} Accuracy: {acc:.4f}")

    best_name = max(results, key=results.get)
    print(f"\n Eng yaxshi model: {best_name} ({results[best_name]*100:.2f}%)")

    plt.figure(figsize=(7,4))
    sns.barplot(x=list(results.keys()), y=list(results.values()), palette="crest")
    plt.title("Model accuracies comparison")
    plt.savefig("visuals/model_comparison.png", dpi=300, bbox_inches='tight')
    plt.close()
    return models[best_name]


def train_model(data):
    vectorizer = TfidfVectorizer(max_features=5000, stop_words='english')
    X = vectorizer.fit_transform(data['text']).toarray()
    y = data['label'].values
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print("\n Model training completed!")
    print("Accuracy:", round(acc, 4))
    print("\nClassification Report:\n", classification_report(y_test, y_pred))

    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.savefig("visuals/confusion_matrix.png", dpi=300, bbox_inches='tight')
    plt.close()

    with open('fake_news_model.pkl', 'wb') as f:
        pickle.dump(model, f)
    with open('vectorizer.pkl', 'wb') as f:
        pickle.dump(vectorizer, f)
    return model, vectorizer


def show_wordcloud(data, label_value):
    text = ' '.join(data[data['label'] == label_value]['text'])
    wc = WordCloud(width=800, height=400, background_color='white').generate(text)
    plt.imshow(wc, interpolation='bilinear')
    plt.axis('off')
    plt.title('REAL NEWS' if label_value == 1 else 'FAKE NEWS')
    plt.savefig(f"results/wordcloud_{'real' if label_value == 1 else 'fake'}.png", dpi=300, bbox_inches='tight')
    plt.close()


def save_results(model_name, accuracy):
    df = pd.DataFrame([[model_name, accuracy]], columns=['Model', 'Accuracy'])
    df.to_csv('results/results_history.csv', mode='a', header=False, index=False)
    print(" Natija CSV faylga yozildi.")


def Predict_news(news_list):
    with open('fake_news_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('vectorizer.pkl', 'rb') as f:
        vectorizer = pickle.load(f)
    tfidf = vectorizer.transform(news_list)
    preds = model.predict(tfidf)
    print("\n Prediction Results:")
    for txt, p in zip(news_list, preds):
        print(f"\nText: {txt}\nPrediction: {'REAL ' if p == 1 else 'FAKE '}")


if __name__ == "__main__":
    data = load_data()
    data = data.sample(5000, random_state=42)
    data['text'] = data['text'].apply(Clean_text_advanced) 

    vectorizer = TfidfVectorizer(max_features=5000, stop_words='english')
    X = vectorizer.fit_transform(data['text']).toarray()
    y = data['label'].values
    X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.2, random_state=42)

    best_model = compare_models(X_train, X_test, y_train, y_test)
    model, vectorizer = train_model(data)

    save_results("Best_Model", accuracy_score(y_test, best_model.predict(X_test)))

    show_wordcloud(data, 1)
    show_wordcloud(data, 0)

    Predict_news([
        "NASA announced a new moon mission next year.",
        "Aliens have been found living under the Eiffel Tower!"
    ])

    print("\nBarcha natijalar 'visuals' va 'results' papkalarida saqlandi!")
