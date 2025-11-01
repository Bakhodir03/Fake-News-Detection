from main import *
import os
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

if __name__ == "__main__":
    # Natijalar uchun papka yaratish
    output_dir = "results"
    os.makedirs(output_dir, exist_ok=True)

    # 1️ Ma'lumotlarni yuklash
    print("Ma'lumotlar yuklanmoqda...")
    data = load_data()

    # 2️ Ma'lumotlarni tahlil qilish
    print(" Ma'lumotlar tahlil qilinmoqda...")
    Explore_data(data)

    # # 3️ Matnlarni tozalash
    # print(" Matnlar tozalanmoqda...")
    # data['text'] = data['text'].apply(Clean_text_advanced)

    # 4️TF-IDF vektor tayyorlash
    print("TF-IDF vektorlar yaratilmoqda...")
    vectorizer = TfidfVectorizer(max_features=5000, stop_words='english')
    X = vectorizer.fit_transform(data['text']).toarray()
    y = data['label'].values

    # 5️ Train/Test bo‘lish
    print(" Train/Test bo‘linmoqda...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 6️ Modellarni solishtirish va eng yaxshisini topish
    print(" Modellar solishtirilmoqda...")
    best_model = compare_models(X_train, X_test, y_train, y_test)

    # 7️Tanlangan modelni o‘qitish
    print(" Eng yaxshi model o‘qitilmoqda...")
    model, vectorizer = train_model(data)

    # 8️Natijani CSV faylga saqlash
    acc = accuracy_score(y_test, best_model.predict(X_test))
    save_results("Best_Model", acc)
    print(f" Eng yaxshi model aniqligi: {acc:.4f}")

    # 9️ WordCloudlarni yaratish va saqlash
    print(" WordCloud rasmlari yaratilmoqda...")

    # Real yangiliklar uchun
    plt.figure(figsize=(8, 6))
    show_wordcloud(data, label_value=1)
    plt.savefig(os.path.join(output_dir, "Real_WordCloud.png"), dpi=300, bbox_inches='tight')
    plt.show()

    # Fake yangiliklar uchun
    plt.figure(figsize=(8, 6))
    show_wordcloud(data, label_value=0)
    plt.savefig(os.path.join(output_dir, "Fake_WordCloud.png"), dpi=300, bbox_inches='tight')
    plt.show()

    print(f"WordCloud rasmlari '{output_dir}' papkasida saqlandi!")

    # Sinov uchun yangi yangiliklarni bashorat qilish
    print("\nYangi yangiliklarni sinovdan o‘tkazish:")
    Predict_news([
        "NASA announced a new moon mission next year.",
        "Aliens have been found living under the Eiffel Tower!"
    ])
