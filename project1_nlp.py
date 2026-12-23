
# Essential libraries for your cybersecurity detective work
import pandas as pd
import numpy as np
import os
import re
import docx
import pdfplumber
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from transformers import pipeline
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import gensim
from gensim import corpora
from gensim.utils import simple_preprocess
from deep_translator import GoogleTranslator
from langdetect import detect
from langdetect.lang_detect_exception import LangDetectException
import warnings
import logging
import matplotlib.pyplot as plt
from IPython.display import display


# DATA PREPROCESSING + CLEANING
# - Handle multiple file formats (PDF, DOCX, text)
# - Language detection and translation
# - Text cleaning and tokenization
# - Metadata extraction (source type, publication date, etc.)

def load_files(file_path): 
    # load files helper fnc

    text = "" #initialize bc using inside the if statement

    if file_path.lower().endswith(".pdf"):
        # handle PDF -- extract text page by page
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text() or ""
                text += " " + page_text

    elif file_path.lower().endswith(".docx"):
        # handle DOCX -- iterate over each paragraph
        doc = docx.Document(file_path)
        for p in doc.paragraphs:
            text += " " + (p.text or "")

    elif file_path.lower().endswith(".txt"):
        # handle TXT -- read, ignore any errors
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()

    else:
        # if there's a file of some other type, throw an error
        raise ValueError(f"Unsupported file type: {file_path}")
    
    return text


def language_handling(text):
    """
    Language detection for the text. Translate to English if needed. 
    """
    try:
        #don't need the whole text for just detection. Speeds things up + is just as accurate
        lang = detect(text[:500]) 
    except LangDetectException:
        lang = "unknown"

    # TRANSLATION (if not English and language is known) 
    # to analyze documents in other languages
    if lang not in ("en", "unknown"):
        print("TRANSLATING...")
        try:
            text = GoogleTranslator(source="auto", target="en").translate(text)
        except Exception:
            # if translation fails, just keep original text. Avoids crashing
            pass


def load_and_process_document(file_path):
    """
    Handles PDF, DOCX, and text files with language detection and translation.
    
    The 3 found articles are in this folder too, so they're included when we
    iterate over all files in the data directory.

    Parameters: 
        file_path (str): the path to the current file being loaded + processed 

    Return: 
        str: text extracted from the document. Cleaned, whitespace-normalized, and in English, if possible.
    """

    # load files, return their raw text
    text = load_files(file_path)

    # get rid of images, we're only analysing the text in this program
    # get rid of leading/trailing whitespace
    text = text.strip()
    if not text:
        return ""

    # handle language -- detect language, translate if not English
    language_handling(text)

    # CLEANING -- normalize whitespace
    text = re.sub(r"\s+", " ", text)
    text = text.strip()

    return text


# SENTIMENT ANALYSIS
def detect_sentiment_vader(text, vader):
    """
    Quick sentiment analysis using VADER.
    Perfect for news articles and social media content.

    Parameters:
        text (str): the text of the document being analysed
        vader: the object analyzing the document -- an instance of VADER SentimentIntensityAnalyser
    
    Return:
        tuple:
            label (str): if the text is biased, either "positive", "neutral", or "negative"
            scores (dict): the full VADER polarity scores dictionary with keys 'neg', 'neu', 'pos', and 'compound' (floats)
    """
    scores = vader.polarity_scores(text)

    # Thresholds are based on VADER documentation for compound score
    if scores["compound"] >= 0.05:
        label = "positive"
    elif scores["compound"] <= -0.05:
        label = "negative"
    else:
        label = "neutral"
    return label, scores

def detect_sentiment_transformer(text, transformer_model):
    """
    Contextual transformer-based sentiment detection.

    Parameters:
        text(str): the text to classify
        transformer_model: callable obj that returns label, score

    Return: 
        tuple:
            label (str): the sentiment label
            score (float): the confidence score (probability) of that label
    """
    # limit length for speed, especially during testing
    result = transformer_model(text, truncation=True, max_length=512)[0]
    return result["label"], result["score"]

def calculate_bias_severity(context_score):
    # calculate the severity of the bias
    # helpful for visualization later
    s = 0 #initialize the bias severity as none/irrelevant
    if context_score > 10: 
        s = "high"
    elif context_score > 5:
        s = "medium"
    else:
        s = "low"
    return s

def detect_bias_indicators(text, bias_type, window_size): 
    """
    Spot hidden agendas in cybersecurity reporting.
    Remember: context matters, not just keyword frequency!

    Parameters:
        text (str): the text from the document being analyzed. Already cleaned. 
        bias_type (str): the type of bias currently being looked for
        window_size (int): the number of words/tokens before/after the keyword currently being looked at to analyze, in order to get context
    """

    # keywords that indicate bias
    bias_keywords = {
        "commercial": [
        # Core commercial terms
        "commercial", "partner", "solution", "exclusive", "enterprise-grade",
        "industry-leading", "market leader", "product line", "market", "expensive",
        # Business & vendor language
        "vendor", "subscription", "premium", "upgrade", "pricing", "roi",
        "licensing", "platform", "bundle", "cloud offering", "service tier",
        "deployment", "proprietary", "infrastructure", "capital investment",
        # Sales/marketing
        "ecosystem", "stack", "integration", "oem", "rollout", "roadmap",
        "beta release", "pilot program", "customer base", "commercial model",
        "value-added", "competitive advantage", "cost-effective", "billing",
        "freemium", "multitenant", "sla", "service agreement"
        ],

        "political": [
            # Core political terms
            "political", "regime", "sanctions", "foreign influence", "state-backed",
            "geopolitical", "destabilization",
            # Government bodies
            "government", "administration", "parliament", "congress", "ministry",
            "cabinet", "homeland security", "defense department", "intelligence agency",
            "officials", "lawmaker", "policy", "legislation",
            # International relations
            "diplomatic", "treaty", "alliance", "state actor", "foreign adversary",
            "embassy", "sovereignty", "territorial dispute",
            # Elections
            "election", "electoral", "ballot", "vote tampering", "voting systems",
            # Political themes
            "propaganda", "censorship", "cyber warfare", "espionage",
            "national security", "state surveillance"
        ],

        "ideological": [
            # Beliefs, values, identity
            "ideological", "freedom", "activist", "oppression", "movement", "cause",
            "resistance", "reform", "values", "belief system", "moral", "ethical",
            "equality", "justice", "rights", "religious", "conservative", "liberal",
            "progressive", "traditional", "cultural values", "identity", "philosophy",
            # Social issues / activism
            "inclusivity", "social justice", "identity politics", "heritage",
            "cultural purity", "grassroots", "advocacy", "campaigning", "mobilization",
            "systemic change", "cultural revolution", "moral decline",
            # Societal frames
            "ideological stance", "cultural norms", "belief-driven"
        ],

        # Fear/drama bias 
        "fear": [
            "fear", "panic", "danger", "catastrophe", "disaster", "chaos",
            "collapse", "crisis", "emergency", "nightmare scenario", "threat",
            "shock", "horror"
        ],
    }

    # context indicators/patterns that suggest there might be a bias
    bias_patterns = {
        "commercial": [
            "best", "only", "must", "essential", "perfect", "revolutionary",
            "breakthrough", "unmatched", "superior", "recommended", "robust",
            "innovative", "cutting-edge", "state-of-the-art", "unparalleled",
            "highly rated", "optimized", "trusted", "endorsed",
            # More commercial persuasion
            "exclusive offer", "must-have", "proven results", "leading provider",
            "industry standard", "top-rated", "flagship", "market-dominating"
        ],

        "political": [
            "evil", "corrupt", "dangerous", "threat", "enemy", "villain",
            "destroy", "attack", "hostile", "treason", "traitor", "unpatriotic",
            "radical", "extremist", "subversive", "rogue nation", "aggressor",
            "moral obligation", "defend our values",
            # More narrative-driven political framing
            "illegitimate", "tyrannical", "dictatorial", "propaganda machine",
            "foreign puppet", "agenda-driven", "brainwashing"
        ],

        "ideological": [
            "always", "never", "obviously", "clearly", "everyone knows",
            "undeniable", "proven", "fact", "moral duty", "right side of history",
            "enlightened", "ignorant", "backwards", "woke", "anti-woke",
            "radical agenda", "indoctrination",
            # More ideological persuasion
            "freedom-loving", "traditionalist", "degenerate", "heretical",
            "virtuous", "immoral", "righteous", "corrupting", "divisive"
        ], 

        "fear": [
            "terrifying", "shocking", "horrifying", "nightmare", "devastating",
            "alarming", "grave threat", "crushing", "catastrophic",
            "panic-inducing", "chaotic", "bone-chilling",
            # Extra sensational words
            "doomsday", "apocalypse", "panic", "mass hysteria", "meltdown"
        ]
}


    # context indicators/patterns that suggest the text is neutral/factual
    neutral_patterns = ["according to", "reported", "stated", "announced", "data shows",
                       "research indicates", "study found", "officials said", "sources",
                       "allegedly", "claimed", "documented", "confirmed by", "verified",
                       "analysis suggests", "experts say", "records show"]
    
    keywords = bias_keywords.get(bias_type, [])
    bias_pattern_words = bias_patterns.get(bias_type, [])
    tokens = word_tokenize(text.lower()) #tokenize text

    # initialize
    bias_instances = [] #store each instance of a bias found
    context_score = 0 #count the score

    #iterate over each token (AKA each word)
    for i, token in enumerate(tokens):
        # Check if this token or nearby tokens match any bias keyword
        token_matches = False
        matched_keyword = None
        
        for keyword in keywords:
            # Check exact match or if keyword is part of compound word
            if keyword in token or token in keyword:
                token_matches = True
                matched_keyword = keyword
                break
        
        if token_matches:
            # Extract context window
            start = max(0, i - window_size) # start at the beginning, iterate through
            end = min(len(tokens), i + window_size + 1) # end at start+window_size, or if the text ends before then
            context = tokens[start:end] # define the context window
            
            # Count bias pattern words in context
            bias_count = sum(1 for word in context if word in bias_pattern_words)
            
            # Count neutral words in context
            neutral_count = sum(1 for word in context if word in neutral_patterns)
            
            # Calculate bias for this instance
            # If bias patterns > neutral patterns, it's biased
            if bias_count > 0:  # any bias pattern triggers scoring
                bias_strength = bias_count - (neutral_count * 0.8)  # Neutral words reduce score but don't eliminate it
                
                if bias_strength > 0:
                    # if there is a bias, add to the dictionary of instances of biases
                    context_score += bias_strength #context_score = bias patterns - neutral influence
                    
                    bias_instances.append({
                        "keyword": matched_keyword,
                        "context": ' '.join(context[:15]),  # Show first 15 words of context
                        "bias_strength": bias_strength,
                        "bias_words_found": [w for w in context if w in bias_pattern_words],
                        "position": i
                    })
    
    # calculate the severity of the bias
    s = calculate_bias_severity(context_score)

    return {
        "bias_type": bias_type,
        "context_aware_score": context_score,
        "instance_count": len(bias_instances),
        "top_instances": bias_instances[:5], # top 5 examples of bias
        "severity": s
    }


# TOPIC MODELING HELPERS
def preprocess_for_topic_modeling(text, stop_words):
    # helper fnc for topic modeling --> preprocessing
    tokens = simple_preprocess(text, deacc=True)
    tokens = [t for t in tokens if t not in stop_words]
    return tokens

def calculate_prevalence(num_topics, lda, corpus, dictionary, topics):
    # calculate topic prevalence across all documents
    topic_prevalence = []
    for topic_id in range(num_topics):
        # sum the probability of each topics (topic_id) across all documents
        total_prob = sum(
            prob for doc_topics in lda.get_document_topics(corpus, minimum_probability=0)
            for t_id, prob in doc_topics if t_id == topic_id
        )
        topic_prevalence.append((topic_id, total_prob))
    return lda, corpus, dictionary, topics, topic_prevalence


def perform_topic_modeling(documents, num_topics, stop_words):
    """
    Discover hidden patterns across different sources.
    What themes keep appearing?

    Look at all documents.
    Return LDA model + topics.

    Parameters:
        documents (list[str]): text to analyze. A list of strings making up the document.
        num_topics (int): number of topics to infer with LDA
        stop_words (set or list): stopwords to filter out during preprocessing

    Return: 
        tuple:
            lda (gensim.models.LdaModel): Trained LDA model object
            corpus (list[list[tuple]]): Gensim corpus in bag-of-words format. (list of (token_id, count) tuples for each document)
            dictionary (gensim.corpora.Dictionary): mapping of token IDs to words
            topics (list[tuple]): list of topic descriptors
    """
    processed_docs = [preprocess_for_topic_modeling(doc, stop_words) for doc in documents]
    dictionary = corpora.Dictionary(processed_docs)
    corpus = [dictionary.doc2bow(doc) for doc in processed_docs]

    lda = gensim.models.LdaModel(
        corpus=corpus,
        id2word=dictionary,
        num_topics=num_topics,
        passes=10,
        random_state=42
    )

    topics = lda.print_topics(num_words=8)
    return calculate_prevalence(num_topics, lda, corpus, dictionary, topics)


# VISUALIZATIONS
def visualization_1(df_results):
    # Overall Sentiment Visualization
    # Sentiment distribution across source types (VADER)
    plt.figure(figsize=(8, 5)) # create obj

    # display the DF of which is pos/neg/neutral as a bar graph
    df_results['vader_sentiment'].value_counts().plot(kind='bar')

    plt.title("Sentiment Distribution Across Articles (VADER)")
    plt.xlabel("Sentiment")
    plt.ylabel("Number of Articles")
    plt.tight_layout()
    plt.show()


def visualization_2(df_results):
    # Bias Visualization (1)
    # bias scores
    plt.figure(figsize=(12, 6))
    
    # truncate long file names
    files = [f[:20] + "..." if len(f) > 20 else f for f in df_results["file"]]
    
    commercial_scores = [b["context_aware_score"] for b in df_results["commercial_bias"]]
    political_scores = [b["context_aware_score"] for b in df_results["political_bias"]]
    ideological_scores = [b["context_aware_score"] for b in df_results["ideological_bias"]]
    fear_scores = [b["context_aware_score"] for b in df_results["fear_bias"]]

    
    x = np.arange(len(files))
    width = 0.2
    
    plt.bar(x - 1.5*width, commercial_scores, width, label='Commercial', alpha=0.8, color="#2799e5")
    plt.bar(x - 0.5*width, political_scores, width, label='Political', alpha=0.8, color="#9922b6")
    plt.bar(x + 0.5*width, ideological_scores, width, label='Ideological', alpha=0.8, color='#2ecc71')
    plt.bar(x + 1.5*width, fear_scores, width, label='Fear', alpha=0.8, color="#c21781")
    
    plt.xticks(x, files, rotation=45, ha='right', fontsize=8)
    plt.ylabel("Context-Aware Bias Score")
    plt.xlabel("Articles")
    plt.title("Context-Aware Bias Analysis by Type")
    plt.legend()
    plt.tight_layout()
    plt.show()


def visualization_3(df_results):
    # Bias Visualization (2)
    # HEATMAP: Bias severity across all articles and bias types
    fig, ax = plt.subplots(figsize=(12, 8)) #create graph object
    
    # truncate long file names or else they'll stretch off the page!
    files = [f[:30] + "..." if len(f) > 30 else f for f in df_results["file"]]
    
    # Create matrix of bias scores
    # convert the DF into a 2D numerical array, so imshow() can convert that into a colours--AKA a heatmap
    bias_matrix = []
    for _, row in df_results.iterrows():
        bias_matrix.append([
            row["commercial_bias"]["context_aware_score"],
            row["political_bias"]["context_aware_score"],
            row["ideological_bias"]["context_aware_score"],
            row["fear_bias"]["context_aware_score"]
        ])
    bias_matrix = np.array(bias_matrix) # make matrix into NumPy arr
    
    # Create heatmap
    im = ax.imshow(bias_matrix, cmap='YlOrRd', aspect='auto') # imshow() displays 2D functions as colours
    
    # Set ticks + labels
    bias_types = ['Commercial', 'Political', 'Ideological', 'Fear']
    ax.set_xticks(np.arange(len(bias_types)))
    ax.set_yticks(np.arange(len(files)))
    ax.set_xticklabels(bias_types)
    ax.set_yticklabels(files)
    
    # no need to rotate the ticks for this one, they look better level
    
    # Add text annotations
    for i in range(len(files)):
        for j in range(len(bias_types)):
            # vary text colour (black/white) based on the colour of the background cell
            text_colour = "white" if bias_matrix[i, j] > bias_matrix.max() * 0.6 else "black"
            text = ax.text(j, i, f'{bias_matrix[i, j]:.1f}',
                          ha="center", va="center", color=text_colour, fontsize=10)
    
    # Add colourbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Bias Score', rotation=270, labelpad=20)
    
    # Labels and title
    ax.set_xlabel("Bias Type", fontsize=12)
    ax.set_ylabel("Articles", fontsize=12)
    ax.set_title("Bias Intensity Heatmap: All Articles & Bias Types", fontsize=14, pad=20)
    
    plt.tight_layout()
    plt.show()


def vizualization_4(df_results): 
    # Bias vs. Sentiment Visualization
    # Scatter plot showing the relationship between bias and sentiment

    fig, ax = plt.subplots(figsize=(16, 9))
    
    # Calculate total bias score per article
    total_bias = [
        row["commercial_bias"]["context_aware_score"] +
        row["political_bias"]["context_aware_score"] +
        row["ideological_bias"]["context_aware_score"] +
        row["fear_bias"]["context_aware_score"]
        for _, row in df_results.iterrows()
    ]
    
    # Map sentiment to numeric values
    sentiment_map = {"negative": -1, "neutral": 0, "positive": 1}
    sentiment_numeric = [sentiment_map[s] for s in df_results["vader_sentiment"]]
    
    # Create scatter plot with larger points
    colours = ['#e74c3c' if s == -1 else '#95a5a6' if s == 0 else '#27ae60' 
              for s in sentiment_numeric]
    
    scatter = ax.scatter(total_bias, sentiment_numeric, c=colours, s=200, alpha=0.7, 
                edgecolors='black', linewidths=2, zorder=3)
    
    # Group points by sentiment for smarter label positioning
    sentiment_groups = {"negative": [], "neutral": [], "positive": []}
    for i, (bias, sent, file) in enumerate(zip(total_bias, sentiment_numeric, df_results["file"])):
        sentiment_groups[list(sentiment_map.keys())[list(sentiment_map.values()).index(sent)]].append({
            'index': i, 'bias': bias, 'sentiment': sent, 'file': file
        })
    
    # Position labels with intelligent spreading
    for sentiment_name, points in sentiment_groups.items():
        # Sort by bias score to spread labels left-to-right
        points.sort(key=lambda x: x['bias'])
        
        for idx, point in enumerate(points):
            file = point['file']
            bias = point['bias']
            sent = point['sentiment']
            
            # Truncate file names
            label = file[:35] + "..." if len(file) > 35 else file
            
            # Calculate vertical offset based on cluster position
            if sentiment_name == "negative":
                y_offset = 0.15 if idx % 2 == 0 else -0.15
            elif sentiment_name == "neutral":
                y_offset = 0.12 if idx % 2 == 0 else -0.12
            else:  # positive
                y_offset = 0.15 if idx % 2 == 0 else -0.15
            
            # Add horizontal offset for dense clusters
            x_offset = (idx - len(points)/2) * 2 if len(points) > 3 else 0
            
            ax.annotate(label, 
                        xy=(bias, sent),
                        xytext=(bias + x_offset, sent + y_offset),
                        fontsize=8,
                        ha='center',
                        bbox=dict(boxstyle='round,pad=0.4', 
                                 facecolor='white', 
                                 alpha=0.85, 
                                 edgecolor='gray',
                                 linewidth=1),
                        arrowprops=dict(arrowstyle='->', 
                                      connectionstyle='arc3,rad=0.1', 
                                      color='gray', 
                                      lw=0.8,
                                      alpha=0.6),
                        zorder=2)
    
    # Create hover annotation (initially invisible)
    annot = ax.annotate("", xy=(0,0), xytext=(10,10), textcoords="offset points",
                        bbox=dict(boxstyle="round,pad=0.5", facecolor="white", 
                                 edgecolor="black", alpha=0.9, linewidth=2),
                        fontsize=10, fontweight='bold', zorder=10)
    annot.set_visible(False)
    
    # Hover event handler
    def on_hover(event):
        if event.inaxes == ax:
            # Check if mouse is over any point
            cont, ind = scatter.contains(event)
            if cont:
                # Get index of the point
                point_idx = ind["ind"][0]
                
                # Get file name and bias info
                file_name = df_results.iloc[point_idx]["file"]
                bias_val = total_bias[point_idx]
                sent_val = list(sentiment_map.keys())[list(sentiment_map.values()).index(sentiment_numeric[point_idx])]

                # Wrap long text
                if len(file_name) > 40:
                    wrapped_name = file_name[:40] + "\n" + file_name[40:]
                else:
                    wrapped_name = file_name

                # Position details on side furthest from the side
                # if point is on right half of plot, show tooltip on left, & vice versa
                x_range = max(total_bias) - min(total_bias)
                x_midpoint = min(total_bias) + x_range / 2
                
                if bias_val > x_midpoint:
                    # Point is on right side, show tooltip on left
                    x_offset = -15
                    h_align = 'right'
                else:
                    # Point is on left side, show tooltip on right
                    x_offset = 15
                    h_align = 'left'


                
                # Update annotation
                annot.xy = (bias_val, sentiment_numeric[point_idx])
                annot.set_position((x_offset, 10))
                annot.set_horizontalalignment(h_align)
                text = f"{file_name}\nBias Score: {bias_val:.1f}\nSentiment: {sent_val.capitalize()}"
                annot.set_text(text)
                annot.set_visible(True)
                fig.canvas.draw_idle()
            else:
                if annot.get_visible():
                    annot.set_visible(False)
                    fig.canvas.draw_idle()
    
    # Connect the hover event
    fig.canvas.mpl_connect("motion_notify_event", on_hover)
    
    # Styling
    ax.set_xlabel("Total Bias Score", fontsize=14, fontweight='bold')
    ax.set_ylabel("Sentiment (VADER)", fontsize=14, fontweight='bold')
    ax.yaxis.set_label_coords(-0.05, 0.5) # move label R so it's not off the screen
    ax.set_title("Relationship Between Bias and Sentiment (Hover over points for details)", 
                fontsize=16, fontweight='bold', pad=20)
    ax.set_yticks([-1, 0, 1])
    ax.set_yticklabels(['Negative', 'Neutral', 'Positive'], fontsize=12)
    plt.xticks(fontsize=11)
    
    # Grid and reference line
    ax.axhline(y=0, color='black', linestyle='--', alpha=0.4, linewidth=1.5)
    ax.grid(alpha=0.25, linestyle='--', linewidth=0.5)
    
    # Extend limits to accommodate labels
    ax.set_ylim(-1.4, 1.4)
    ax.set_xlim(min(total_bias) - 10, max(total_bias) + 10)
    
    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#e74c3c', alpha=0.7, edgecolor='black', label='Negative Sentiment'),
        Patch(facecolor='#95a5a6', alpha=0.7, edgecolor='black', label='Neutral Sentiment'),
        Patch(facecolor='#27ae60', alpha=0.7, edgecolor='black', label='Positive Sentiment')
    ]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=11, framealpha=0.9)
    
    plt.tight_layout()
    plt.show()

# In terminal, a table of the most prevalent topics from topic modeling
def display_topics_table(lda, topic_prevalence):
    """
    Display topics in a formatted table sorted by prevalence.
    
    Parameters:
        lda: Trained LDA model
        topic_prevalence: List of (topic_id, prevalence_score) tuples sorted by prevalence
    """
    print("\n" + "="*100)
    print("TOPICS DISCOVERED (sorted by prevalence)")
    print("="*100)
    
    # Create data for DataFrame
    topic_data = []
    for rank, (topic_id, prevalence) in enumerate(topic_prevalence, 1):
        # Get the topic keywords
        topic_words = lda.show_topic(topic_id, topn=8)
        keywords = ", ".join([word for word, _ in topic_words])
        
        topic_data.append({
            "Rank": rank,
            "Topic ID": topic_id,
            "Prevalence": f"{prevalence:.2f}",
            "Top Keywords": keywords
        })
    
    df_topics = pd.DataFrame(topic_data)
    display(df_topics)
    print("="*100)



def main():
    # SET UP
    # set up workspace
    warnings.filterwarnings('ignore')
    logging.getLogger().setLevel(logging.WARNING)

    # Set up your investigation workspace
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(script_dir, 'data')
    output_dir = os.path.join(script_dir, 'reports')
    os.chdir(script_dir)
    os.makedirs(output_dir, exist_ok=True)

    # Set working directory

    # Configure pandas for better data display
    pd.options.mode.chained_assignment = None
    pd.set_option('display.max_rows', 30)
    pd.set_option('display.max_columns', None)
    pd.set_option('display.expand_frame_repr', False)
    pd.set_option('max_colwidth', None)

    print("🕵️ Your cybersecurity detective workspace is ready!")

    # NLTK / GLOBAL SETUP
    # make sure stopwords exist
    nltk_resources = ["stopwords", "punkt", "punkt_tab"]
    for res in nltk_resources:
        try:
            if res == "punkt_tab":
                nltk.data.find(f"tokenizers/{res}")
            else:
                nltk.data.find(f"corpora/{res}")
        except LookupError:
            nltk.download(res)

    try:
        stop_words = set(stopwords.words("english"))
    except LookupError:
        nltk.download("stopwords")
        stop_words = set(stopwords.words("english"))

    # setup sentiment tools
    vader = SentimentIntensityAnalyzer() # initialize a model of vader
    transformer_model = pipeline("sentiment-analysis", framework="pt") # initialize a model of the transformer sentiment analyzer
    # remember to pass these models into all the functions that are doing sentiment analysis! 


    # FIND ALL ARTICLES (including the 3 extra ones) in data_dir
    article_extensions = (".pdf", ".docx", ".txt")

    # find the path to each article in the folder
    article_paths = [
        os.path.join(data_dir, fname)
        for fname in os.listdir(data_dir)
        if fname.lower().endswith(article_extensions)
    ]

    # error handling
    if not article_paths:
        print("No article files found in data_dir. Check your paths/extensions.")
        return

    # if this prints, it's working! 
    print("Found the following article files:")
    for p in article_paths:
        print(" -", p)

    # LOAD + CLEAN ALL DOCUMENTS
    print()
    documents = []
    for path in article_paths:
        print(f"Processing Article: {path}")
        doc_text = load_and_process_document(path)
        # make sure all the documents are readable
        if not doc_text:
            print("   (Warning: empty or unreadable text)")
        documents.append(doc_text)

    # ANALYSE EACH DOCUMENT INDIVIDUALLY
    results = []
    for doc, path in zip(documents, article_paths):
        # pass the document being analyzed + the model doing the analysis
        vader_label, vader_scores = detect_sentiment_vader(doc, vader)
        deep_label, deep_score = detect_sentiment_transformer(doc, transformer_model)

        # analyze each bias type, context-aware
        window_size = 5 # here, not in fnc calls, so it's easier to change
        commercial_bias = detect_bias_indicators(doc, 'commercial', window_size)
        political_bias = detect_bias_indicators(doc, 'political', window_size)
        ideological_bias = detect_bias_indicators(doc, 'ideological', window_size)
        fear_bias = detect_bias_indicators(doc, 'fear', window_size)

        # keep track of the results for each document so they can be visualized + compared later
        results.append({
            "file": os.path.basename(path),
            "vader_sentiment": vader_label,
            "vader_scores": vader_scores,
            "deep_sentiment": deep_label,
            "deep_score": deep_score,
            "commercial_bias": commercial_bias,
            "political_bias": political_bias,
            "ideological_bias": ideological_bias,
            "fear_bias": fear_bias
        })

    # SUMMARY DATAFRAME (of individual document findings)
    # this dataframe is what will be used to create the visualizations
    # may as well look at it alone too so we can see the raw data to check the graph
    df_results = pd.DataFrame(results)
    display(df_results)

    # TOPIC MODELING ACROSS ALL DOCUMENTS
    # compare the documents to each other, find patterns
    lda, _, _, _, topic_prevalence = perform_topic_modeling(documents, 5, stop_words)

    # set fonts for graphs
    plt.rcParams['font.family'] = 'Georgia'

    # display topics in a sorted table
    display_topics_table(lda, topic_prevalence)

    # VISUALIZATIONS
    # take all the data + graph it
    visualization_1(df_results)
    visualization_2(df_results)
    visualization_3(df_results)
    vizualization_4(df_results)


if __name__ == "__main__":
    main()


