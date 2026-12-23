# Sentiment and Bias Anlysis of Cybersecurity Threat Reports

NLP-based sentiment analysis, contextual bias detection, and topic modeling of cybersecurity threat intelligence reports using Python and machine learning techniques. 

## Project Overview
This project analyzes a collection of 20 cybersecurity articles from government, media, vendor, and independent sources to investigate sentiment, identify potential reporting biases, and uncover recurring themes within cybersecurity reporting.

Using Natural Language Processing (NLP), sentiment analysis, context-aware bias detection, and topic modeling, the project explores how cybersecurity threats are presented across different sources and identifies patterns in reporting language.

## Objectives
- Analyze the sentiment and polarity of cybersecurity articles.
- Identify commercial, political, ideological, and fear-related biases.
- Examine relationships between sentiment and detected bias.
- Discover recurring themes and hidden topics across articles.
- Compare reporting patterns across different source types.

## Technologies & Libraries
- Python – Primary programming language
- NLTK – Text tokenization and natural language processing
- VADER – Rule-based sentiment analysis
- Transformers – Context-aware sentiment classification
- Gensim – Text preprocessing and topic modeling
- Latent Dirichlet Allocation (LDA) – Topic discovery
- Pandas / NumPy – Data processing and analysis
- Matplotlib / Seaborn – Data visualization

## Methodology
1. Data collection & preprocessing
2. Sentiment Analysis
3. Context-aware bias detection
4. Topic modeling

## Repository Contents
- data -- Folder containing all the cybersecurity threat reports used as the dataset. 
- Bias-Sentiment Analysis Report.pdf -- Formal project report documenting the research objectives, methodology, analysis, results, and conclusions.
- project1_nlp.py -- Python file containing the project's data preprocessing, NLP implementation, sentiment analysis, contextual bias detection, topic modeling, and visualizations. 
- Sentiment-Bias Analysis of Cyber Threat Reports.ipynb -- Jupyter Notebook version of the project1_nlp.py file.  
- visualizations.pdf -- Collection of all the data visualizations from the Jupyter Notebook file.
