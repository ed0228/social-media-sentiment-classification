# Text Classification Analysis for Social Media User Comments

A comprehensive Natural Language Processing (NLP) project focused on sentiment and text classification for social media user comments (including Weibo datasets). This project explores a complete pipeline from traditional machine learning to state-of-the-art deep learning models.

## 🚀 Key Contributions & Methodologies

* **Traditional Machine Learning**: 
  * Utilized `Scikit-learn` in Python for processing text data and extracting features.
  * Trained baseline models including Naive Bayes, Logistic Regression, and Linear SVC.
* **Ensemble Methods**: 
  * Experimented with advanced ensemble learning techniques to boost predictive performance.
  * Implemented Hard/Soft Voting, Classifier Stacking, and Random Forest.
* **Deep Learning & Transformers**: 
  * Leveraged `PyTorch` to implement neural network architectures for sentiment classification of Weibo comments.
  * Built Multilayer Perceptron (MLP), Convolutional Neural Networks (CNN), and Long Short-Term Memory (LSTM) networks.
  * Fine-tuned state-of-the-art Transformer-based models, including **BERT** and **GPT-2**, achieving superior classification results.

## 📁 Repository Structure

* `01_data_cleaner.ipynb`: Data preprocessing and text cleaning.
* `02_traditional_clf.ipynb`: Implementation of Naive Bayes, Logistic Regression, and Linear SVC.
* `03_ensemble_voting.ipynb` / `04_ensemble_stacking.ipynb`: Ensemble learning strategies.
* `05_dl_mlp.ipynb` / `06_dl_cnn.ipynb` / `07_dl_lstm.ipynb`: PyTorch-based neural networks.
* `08_transformer_bert.ipynb` / `09_transformer_gpt2.ipynb`: Transformer model fine-tuning.

## 🛠️ Tech Stack
* **Language**: Python
* **Libraries**: `PyTorch`, `Scikit-learn`, `Transformers` (Hugging Face), `Pandas`, `NLTK`

*(Note: The raw datasets contain thousands of files and are excluded from this repository via `.gitignore` to keep the codebase clean.)*