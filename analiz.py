import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


#CSV dosyasını oku
df = pd.read_csv("sentimentdataset.csv")

# İlk 5 satırı yazdır
print("🟢 İlk 5 satır:")
print(df.head())

# Sütun adlarını yazdır
print("\n🟢 Sütunlar:")
print(df.columns)

# Duygu etiketlerinin dağılımını yazdır
print("\n🟢 Duygu Dağılımı:")
print(df['Sentiment'].value_counts())



# Gereksiz sütunları kaldır
df = df.drop(columns=['Unnamed: 0', 'Unnamed: 0.1'])

# Kontrol et: İlk 5 satırı ve sütun adlarını göster
print("🧹 İlk 5 satır (temizlenmiş):")
print(df.head())

print("\n🧹 Güncel sütunlar:")
print(df.columns)



#Boş hücre var mı kontrol et
print("\n🔍 Hangi sütunda kaç eksik değer var?")
print(df.isnull().sum())

# Tüm satırlarda eksik veri varsa o satırları silelim
df = df.dropna()

# Kontrol et
print("\n🧹 Eksik veriler temizlendi. Yeni boyut:", df.shape)

print("\n📊 Sayısal sütunların özet istatistikleri:")
print(df.describe())

# Retweet dağılımı
plt.figure(figsize=(8, 4))
sns.histplot(df['Retweets'], bins=15, kde=True)
plt.title("Retweet Dağılımı")
plt.xlabel("Retweet Sayısı")
plt.ylabel("Tweet Sayısı")
plt.grid(True)
plt.show()


# Like dağılımı
plt.figure(figsize=(8, 4))
sns.histplot(df['Likes'], bins=15, kde=True)
plt.title("Beğeni (Like) Dağılımı")
plt.xlabel("Beğeni Sayısı")
plt.ylabel("Tweet Sayısı")
plt.grid(True)
plt.show()


#Ay ay tweet sayısı (Bar Chart)
plt.figure(figsize=(8, 4))
sns.countplot(x='Month', data=df)
plt.title("Ay Bazında Tweet Sayısı")
plt.xlabel("Ay")
plt.ylabel("Tweet Sayısı")
plt.grid(True)
plt.show()


#Günün saatine göre tweet yoğunluğu
plt.figure(figsize=(8, 4))
sns.countplot(x='Hour', data=df)
plt.title("Saat Bazında Tweet Yoğunluğu")
plt.xlabel("Saat")
plt.ylabel("Tweet Sayısı")
plt.grid(True)
plt.show()


# En çok geçen ilk 8 duyguyu al
top_sentiments = df['Sentiment'].value_counts().nlargest(8).index
df_top = df[df['Sentiment'].isin(top_sentiments)]

plt.figure(figsize=(10, 5))
sns.countplot(x='Hour', hue='Sentiment', data=df_top)
plt.title("Saat Bazında En Sık Geçen 8 Duygunun Dağılımı")
plt.xlabel("Saat")
plt.ylabel("Tweet Sayısı")
plt.legend(title="Duygu")
plt.grid(True)
plt.show()



# Ay bazında duygu dağılımını çiz
top_sentiments = df['Sentiment'].value_counts().nlargest(8).index
df_top = df[df['Sentiment'].isin(top_sentiments)]

plt.figure(figsize=(10, 5))
sns.countplot(x='Month', hue='Sentiment', data=df_top)
plt.title("Ay Bazında En Sık Görülen 8 Duygunun Dağılımı")
plt.xlabel("Ay")
plt.ylabel("Tweet Sayısı")
plt.legend(title="Duygu", bbox_to_anchor=(1.05, 1), loc='upper left')
plt.grid(True)
plt.tight_layout()
plt.show()


# ==========================================
# 🧹 ADIM A: METİN ÖN İŞLEME (NLP PREPROCESSING)
# ==========================================
import re
import nltk
from nltk.corpus import stopwords
from nltk.sentiment.vader import SentimentIntensityAnalyzer

# Gerekli paketleri indir
nltk.download('stopwords')
nltk.download('punkt')
nltk.download('vader_lexicon')

stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'\[.*?\]', '', text)
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\d+', '', text)
    text = " ".join([word for word in text.split() if word not in stop_words])
    return text

print("\n⏳ Metin temizleme işlemi yapılıyor...")
df['Cleaned_Text'] = df['Text'].apply(clean_text)
print("✅ Metin temizleme tamamlandı!")

# =======================================================
# 🔄 ARA ADIM: ETİKETLERİ STANDARTLAŞTIRMA (3 SINIF)
# =======================================================
print("\n🔧 Etiketler (Sentiment) 3 ana gruba indirgeniyor...")

sia = SentimentIntensityAnalyzer()

def get_standard_label(text):
    # Orijinal metni VADER ile analiz et
    score = sia.polarity_scores(str(text))['compound']
    if score >= 0.05:
        return 'Positive'
    elif score <= -0.05:
        return 'Negative'
    else:
        return 'Neutral'

# Yeni etiketleri oluştur
df['Sentiment_Label'] = df['Text'].apply(get_standard_label)

print("✅ Yeni etiket dağılımı:")
print(df['Sentiment_Label'].value_counts())

# =======================================================
# 🔢 ADIM B: ÖZNİTELİK ÇIKARIMI (TF-IDF VEKTÖRLEŞTİRME)
# =======================================================
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

print("\n🧮 Metinler sayılara dönüştürülüyor (TF-IDF)...")

tfidf = TfidfVectorizer(max_features=5000)
X = tfidf.fit_transform(df['Cleaned_Text']).toarray()

# --- İŞTE DÜZELTİLEN SATIR BURASI! ---
y = df['Sentiment_Label'] 
# -------------------------------------

print(f"✅ Vektörleştirme tamamlandı. Matris Boyutu: {X.shape}")

# ==========================================
# 🤖 ADIM C: MAKİNE ÖĞRENİMİ MODEL EĞİTİMİ
# ==========================================
print("\n🎓 Model eğitiliyor...")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = MultinomialNB()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\n🏆 Model Doğruluk Oranı (Accuracy): %{accuracy * 100:.2f}")

print("\n📊 Sınıflandırma Raporu:")
print(classification_report(y_test, y_pred, zero_division=0))





# ==========================================
# 📈 ADIM D: TREND ANALİZİ (N-GRAM & KONU MODELLEME)
# ==========================================
from sklearn.feature_extraction.text import CountVectorizer
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

print("\n🌍 Trend konular (En sık geçen ikili kelimeler) analiz ediliyor...")

def get_top_ngrams(corpus, n=None, top_k=10):
    # n=2 (Bigram) yani yan yana gelen 2 kelimeyi analiz et (Örn: "yapay zeka")
    vec = CountVectorizer(ngram_range=(n, n), stop_words='english').fit(corpus)
    bag_of_words = vec.transform(corpus)
    
    # Kelimelerin toplam frekansını bul
    sum_words = bag_of_words.sum(axis=0) 
    words_freq = [(word, sum_words[0, idx]) for word, idx in vec.vocabulary_.items()]
    
    # Çoktan aza sırala
    words_freq = sorted(words_freq, key = lambda x: x[1], reverse=True)
    return words_freq[:top_k]

# En popüler 10 ikili kelime grubu (Bigram)
top_bigrams = get_top_ngrams(df['Cleaned_Text'], n=2, top_k=10)

# Sonuçları DataFrame'e çevir
df_trends = pd.DataFrame(top_bigrams, columns=['Konu (Bigram)', 'Frekans'])

print("\n🔥 EN POPÜLER 10 TARTIŞMA KONUSU:")
print(df_trends)

# --- GÖRSELLEŞTİRME ---
plt.figure(figsize=(10, 6))
sns.barplot(x='Frekans', y='Konu (Bigram)', data=df_trends, palette='viridis')
plt.title('Sosyal Medyada En Çok Konuşulan Trend Konular (Bigrams)')
plt.xlabel('Bahsedilme Sayısı')
plt.ylabel('Trend Konular')
plt.grid(True, axis='x', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()

print("\n✅ PROJE TAMAMLANDI! Tüm analizler bitti.")












