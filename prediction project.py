import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

# Load dataset
df = pd.read_csv("IMDb_All_Genres_etf_clean1.csv")
df.columns = df.columns.str.strip()
df = df[['Rating', 'Runtime(Mins)', 'main_genre', 'side_genre']].dropna()

# Combine primary and side genre
df['genre_combined'] = df['main_genre'] + '_' + df['side_genre']

# Features & Labels
X = df[['Rating', 'Runtime(Mins)']].values
y = df['genre_combined'].values

# Scale numerical features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# KNN model
model = KNeighborsClassifier(n_neighbors=5, weights='distance')
model.fit(X_train, y_train)

# Evaluate
accuracy = model.score(X_test, y_test)
print("Model Accuracy:", round(accuracy*100, 2), "%")

# Predict new movie
rating_input = float(input("Enter IMDb rating: "))
duration_input = float(input("Enter movie duration (minutes): "))
pred = model.predict(scaler.transform([[rating_input, duration_input]]))
print("Predicted Genre:", pred[0])
